"""
services/do_api_client.py
-------------------------
Complete DigitalOcean REST v2 API Client, Cloud-Init / Kubernetes / Dockerfile
Artifact Generator & 1-Click Full-Stack Provisioning Blueprint Engine.

Harnesses DigitalOcean v2 APIs (`https://api.digitalocean.com/v2/`):
  - Droplets (CPU / NVIDIA GPU) with zero-SSH `cloud-init` auto-deployment
  - DigitalOcean Kubernetes (DOKS) Clusters + generated K8s Deployment/Service/Ingress/HPA YAML
  - Spaces Edge CDN Endpoints + 1-click Global Cache Purge
  - Regional Cloud Load Balancers (with `/api/health` :8502 health checks & WebSocket sticky sessions)
  - Private VPCs, Cloud Firewalls, Static Reserved IPs
  - Managed PostgreSQL 16 (`pgvector`) & Managed Valkey/Redis
  - Private Container Registry (DOCR) + production Dockerfile generator
  - DNS Domain Records (`A` / `CNAME`)

100% pure-Python stdlib (`urllib.request`) — zero new pip dependencies, zero PySide6, zero `ui/` imports.
"""

from __future__ import annotations

import json
import time
import logging
import os
import re
import urllib.error
import urllib.request
from services.safe_http import urlopen_no_redirect
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from services.auth_db import require_admin
from services.do_cloud_controller import (
    DO_ALLOWED_REGIONS,
    DO_DROPLET_PRESETS,
    scrub_cloud_secrets,
)

logger = logging.getLogger(__name__)

DO_API_BASE = "https://api.digitalocean.com/v2"

EPHEMERAL_GPU_TAG = "klingua-ephemeral-gpu"
EPHEMERAL_GPU_NAME_PREFIX = "klingua-ephemeral-gpu-"
# Exact name of the golden H100 droplet snapshot. Account specific, so it is configuration (fleet.env), not code.
# Empty -> resolve_snapshot_by_name() refuses ("Snapshot exact_name must not be empty") instead of guessing.
DEFAULT_H100_SNAPSHOT_NAME = os.environ.get("LOCALAI_H100_SNAPSHOT_NAME", "").strip()
DEFAULT_H100_SIZE_SLUG = "gpu-h100x1-80gb"
# Public IPv4 of the protected controller droplet. Deliberately NOT hardcoded (this repo is public):
# set LOCALAI_NODE1_PUBLIC_IP in the service environment (see scripts/fleet.env.example).
DEFAULT_NODE1_PUBLIC_IP = os.environ.get("LOCALAI_NODE1_PUBLIC_IP", "").strip()


def resolve_node1_droplet_id(explicit: Any = None) -> str:
    """
    The protected controller droplet id: the explicit argument if given, else `LOCALAI_NODE1_DROPLET_ID`
    (read at call time), else "". There is deliberately no hardcoded default: destructive calls that need
    the id fail closed when it is empty.
    """
    given = str(explicit if explicit is not None else "").strip()
    return given or os.environ.get("LOCALAI_NODE1_DROPLET_ID", "").strip()

NYAYAFLOW_NODE3_TAG = "NAYAY"
NYAYAFLOW_NODE3_NAME = "ubuntu-s-2vcpu-2gb-amd-blr1"
NYAYAFLOW_PROTECTED_TAGS = frozenset({NYAYAFLOW_NODE3_TAG, "nayay", "klingua-nyayaflow"})

NYAYAFLOW_NODE3_BLUEPRINT: Dict[str, Any] = {
    "region": "blr1",
    "size": "s-2vcpu-2gb-amd",
    "image": "ubuntu-24-04-x64",
    "ssh_keys": [],  # filled from LOCALAI_FLEET_SSH_KEY_IDS by build_nyayaflow_node3_blueprint()
    "backups": False,
    "ipv6": False,
    "monitoring": True,
    "tags": [NYAYAFLOW_NODE3_TAG],
    "user_data": "",
    "vpc_uuid": "",  # filled from LOCALAI_NYAYAFLOW_VPC_UUID by build_nyayaflow_node3_blueprint()
    "name": NYAYAFLOW_NODE3_NAME,
}


_SSH_KEY_ID_RE = re.compile(r"^(?:\d{1,12}|[0-9A-Fa-f]{2}(?::[0-9A-Fa-f]{2}){15,31})$")
_UUID_RE = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")


def parse_ssh_key_ids(raw: Any) -> List[Any]:
    """Parses DigitalOcean SSH key ids (numeric) or fingerprints from a list or a comma/space separated string."""
    items = raw.replace(",", " ").split() if isinstance(raw, str) else [str(x) for x in (raw or ())]
    out: List[Any] = []
    for item in (i.strip() for i in items):
        if not item:
            continue
        if not _SSH_KEY_ID_RE.fullmatch(item):
            raise ValueError(f"Invalid DigitalOcean SSH key id/fingerprint: {item!r}")
        out.append(int(item) if item.isdigit() else item)
    return out


def resolve_fleet_ssh_key_ids(explicit: Any = None) -> List[Any]:
    """SSH key ids for fleet droplets: explicit argument, else `LOCALAI_FLEET_SSH_KEY_IDS`, else [] (no hardcoded default)."""
    given = parse_ssh_key_ids(explicit) if explicit else []
    return given or parse_ssh_key_ids(os.environ.get("LOCALAI_FLEET_SSH_KEY_IDS", ""))


def resolve_nyayaflow_vpc_uuid(explicit: Any = None) -> str:
    """VPC for NyayaFlow Node 3: explicit argument, else `LOCALAI_NYAYAFLOW_VPC_UUID`, else "" (invalid values are ignored)."""
    cand = str(explicit if explicit is not None else "").strip() or os.environ.get("LOCALAI_NYAYAFLOW_VPC_UUID", "").strip()
    return cand if _UUID_RE.fullmatch(cand) else ""


NYAYAFLOW_SNAPSHOT_PREFIXES = ("nyayaflow-node3-", "NAYAY-")


def build_nyayaflow_node3_blueprint() -> Dict[str, Any]:
    """The Node 3 blueprint with the account-specific SSH keys and VPC taken from the environment at call time."""
    spec = dict(NYAYAFLOW_NODE3_BLUEPRINT)
    spec["ssh_keys"] = resolve_fleet_ssh_key_ids()
    spec["vpc_uuid"] = resolve_nyayaflow_vpc_uuid()
    return spec


def extract_droplet_ipv4_set(droplet: Dict[str, Any]) -> set[str]:
    """Extracts all public and private IPv4 address strings from a DigitalOcean droplet record."""
    networks = (droplet or {}).get("networks") or {}
    v4_list = networks.get("v4") if isinstance(networks, dict) else []
    out: set[str] = set()
    for item in (v4_list or []):
        if isinstance(item, dict):
            ip = str(item.get("ip_address") or "").strip()
            if ip:
                out.add(ip)
    return out


def extract_droplet_public_ipv4(droplet: Dict[str, Any]) -> str:
    """Returns the primary public IPv4 address of a DigitalOcean droplet record, or `''`."""
    networks = (droplet or {}).get("networks") or {}
    v4_list = networks.get("v4") if isinstance(networks, dict) else []
    for item in (v4_list or []):
        if isinstance(item, dict) and item.get("type") == "public":
            ip = str(item.get("ip_address") or "").strip()
            if ip:
                return ip
    return ""


def extract_droplet_private_ipv4(droplet: Dict[str, Any]) -> str:
    """Returns the private VPC IPv4 address of a DigitalOcean droplet record, or `''`."""
    networks = (droplet or {}).get("networks") or {}
    v4_list = networks.get("v4") if isinstance(networks, dict) else []
    for item in (v4_list or []):
        if isinstance(item, dict) and item.get("type") == "private":
            ip = str(item.get("ip_address") or "").strip()
            if ip:
                return ip
    return ""

DO_SERVICE_MONTHLY_ESTIMATES: Dict[str, int] = {
    "vpc": 0,
    "firewall": 0,
    "reserved_ip": 0,  # Free while attached to a Droplet
    "cdn": 0,          # Included with Spaces ($5/mo base Spaces)
    "dns": 0,
    "load_balancer": 12,
    "pgvector": 15,
    "redis": 15,
    "docr": 5,
    "doks_control_plane": 0,  # Standard DOKS control plane is free; pay per node
}


def _default_do_http(
    method: str,
    url: str,
    headers: Dict[str, str],
    body: Optional[bytes],
    timeout: float = 25.0,
) -> Dict[str, Any]:
    req = urllib.request.Request(url, data=body, headers=headers, method=method.upper())
    try:
        with urlopen_no_redirect(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            parsed = json.loads(raw) if raw.strip() else {}
            return {"ok": True, "status": int(getattr(resp, "status", 200)), "data": parsed}
    except urllib.error.HTTPError as exc:
        err_raw = exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc)
        try:
            err_json = json.loads(err_raw)
        except Exception:
            err_json = {"message": err_raw[:400]}
        return {"ok": False, "status": int(exc.code), "data": err_json, "error": str(err_json.get("message") or err_raw[:300])}
    except Exception as exc:
        return {"ok": False, "status": 0, "data": {}, "error": str(exc)}


def build_klingua_cloud_init_yaml(
    *,
    git_repo: str = "https://github.com/pratiman1/local-ai-document-system.git",
    git_branch: str = "pdf-export-fix_2",
    app_dir: str = "/root/local-ai-document-system",
) -> str:
    """Generates a zero-SSH Ubuntu `cloud-init` user_data script that boots Klingua AI live."""
    return f"""#cloud-config
package_update: true
package_upgrade: false
packages:
  - git
  - python3-venv
  - python3-pip
  - tesseract-ocr
  - fonts-noto
  - fonts-noto-core
  - fonts-noto-extra
  - libharfbuzz0b
  - libfribidi0
  - libraqm0
  - nginx
  - ufw
runcmd:
  - [bash, -lc, "git clone -b {git_branch} {git_repo} {app_dir} || (cd {app_dir} && git pull origin {git_branch})"]
  - [bash, -lc, "cd {app_dir} && python3 -m venv venv && ./venv/bin/pip install --upgrade pip && ./venv/bin/pip install -r requirements.txt"]
  - [bash, -lc, "bash {app_dir}/scripts/do_cloud_orchestrator.sh bootstrap || true"]
  - [bash, -lc, "cp {app_dir}/scripts/localai-streamlit.service /etc/systemd/system/ && cp {app_dir}/scripts/localai-health.service /etc/systemd/system/"]
  - [bash, -lc, "systemctl daemon-reload && systemctl enable --now localai-streamlit localai-health"]
"""


def build_klingua_k8s_manifests_yaml(
    *,
    image: str = "registry.digitalocean.com/klingua-ai/klingua-web:latest",
    namespace: str = "klingua-ai",
    replicas: int = 2,
    domain: str = "klingua.example.com",
) -> str:
    """Generates production DigitalOcean Kubernetes (DOKS) Deployment, Service, PVC, HPA & Ingress YAML."""
    return f"""apiVersion: v1
kind: Namespace
metadata:
  name: {namespace}
---
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: klingua-storage-pvc
  namespace: {namespace}
spec:
  accessModes:
    - ReadWriteOnce
  storageClassName: do-block-storage
  resources:
    requests:
      storage: 50Gi
---
apiVersion: apps/v1
kind: Deployment
metadata:
  name: klingua-web
  namespace: {namespace}
spec:
  replicas: {max(1, int(replicas))}
  selector:
    matchLabels:
      app: klingua-web
  template:
    metadata:
      labels:
        app: klingua-web
    spec:
      containers:
        - name: streamlit
          image: {image}
          ports:
            - containerPort: 8501
              name: http
            - containerPort: 8502
              name: health
          env:
            - name: APP_EXECUTION_MODE
              value: "server"
            - name: LOCALAI_ELASTIC_ENABLED
              value: "true"
          readinessProbe:
            httpGet:
              path: /api/health
              port: 8502
            initialDelaySeconds: 15
            periodSeconds: 10
          volumeMounts:
            - name: storage
              mountPath: /app/storage
      volumes:
        - name: storage
          persistentVolumeClaim:
            claimName: klingua-storage-pvc
---
apiVersion: v1
kind: Service
metadata:
  name: klingua-web-svc
  namespace: {namespace}
spec:
  type: LoadBalancer
  selector:
    app: klingua-web
  ports:
    - name: http
      port: 80
      targetPort: 8501
---
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: klingua-web-hpa
  namespace: {namespace}
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: klingua-web
  minReplicas: {max(1, int(replicas))}
  maxReplicas: {max(2, int(replicas) * 3)}
  metrics:
    - type: Resource
      resource:
        name: cpu
        target:
          type: Utilization
          averageUtilization: 75
"""


def build_klingua_dockerfile() -> str:
    """Generates a production Ubuntu/Python Dockerfile ready for DOCR & DOKS."""
    return """FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 APP_EXECUTION_MODE=server
RUN apt-get update && apt-get install -y --no-install-recommends \\
    tesseract-ocr tesseract-ocr-hin tesseract-ocr-mal tesseract-ocr-tam tesseract-ocr-tel \\
    fonts-noto fonts-noto-core fonts-noto-extra libharfbuzz0b libfribidi0 libraqm0 \\
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8501 8502
CMD ["sh", "-c", "python -m services.health_api & streamlit run web_app.py --server.port 8501 --server.address 0.0.0.0 --server.headless true --server.fileWatcherType none"]
"""


class DigitalOceanAPIClient:
    """Admin-RBAC DigitalOcean REST v2 API client (zero external dependencies)."""

    def __init__(
        self,
        *,
        api_token: str,
        http_fn: Optional[Callable[[str, str, Dict[str, str], Optional[bytes], float], Dict[str, Any]]] = None,
    ) -> None:
        self._token = (api_token or "").strip()
        self._http = http_fn or _default_do_http

    def _request(
        self,
        method: str,
        path: str,
        *,
        payload: Optional[Dict[str, Any]] = None,
        dry_run: bool = False,
    ) -> Dict[str, Any]:
        url = f"{DO_API_BASE}{path if path.startswith('/') else '/' + path}"
        if dry_run:
            return {
                "ok": True,
                "dry_run": True,
                "method": method.upper(),
                "url": url,
                "payload": payload or {},
            }
        if not self._token:
            return {"ok": False, "status": 0, "error": "DigitalOcean API token is required."}
        headers = {
            "Authorization": f"Bearer {self._token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
        res = self._http(method, url, headers, body, 25.0)
        if res.get("error"):
            res["error"] = scrub_cloud_secrets(str(res["error"]), [self._token])
        return res

    # ---- Live Inventory ----
    def fetch_full_inventory(self, *, current_user: Any) -> Dict[str, Any]:
        require_admin(current_user)
        endpoints = {
            "droplets": ("/droplets?per_page=50", "droplets"),
            "kubernetes_clusters": ("/kubernetes/clusters?per_page=25", "kubernetes_clusters"),
            "load_balancers": ("/load_balancers?per_page=25", "load_balancers"),
            "cdn_endpoints": ("/cdn/endpoints?per_page=25", "endpoints"),
            "firewalls": ("/firewalls?per_page=25", "firewalls"),
            "vpcs": ("/vpcs?per_page=25", "vpcs"),
            "databases": ("/databases?per_page=25", "databases"),
            "reserved_ips": ("/reserved_ips?per_page=25", "reserved_ips"),
        }
        out: Dict[str, Any] = {"ok": True, "errors": {}}
        for key, (ep, json_field) in endpoints.items():
            r = self._request("GET", ep)
            if r.get("ok"):
                out[key] = list((r.get("data") or {}).get(json_field) or [])
            else:
                out[key] = []
                out["errors"][key] = r.get("error") or f"HTTP {r.get('status')}"
        if len(out["errors"]) == len(endpoints):
            out["ok"] = False
        return out

    # ---- Compute: Full-Stack Droplet (with cloud-init) ----
    def provision_droplet_fullstack(
        self,
        *,
        current_user: Any,
        name: str,
        region: str = "blr1",
        size: str = "s-4vcpu-8gb",
        vpc_uuid: str = "",
        git_branch: str = "pdf-export-fix_2",
        dry_run: bool = True,
    ) -> Dict[str, Any]:
        require_admin(current_user)
        payload: Dict[str, Any] = {
            "name": name.strip() or "klingua-ai-node",
            "region": region if region in DO_ALLOWED_REGIONS else "blr1",
            "size": size if size in DO_DROPLET_PRESETS else "s-4vcpu-8gb",
            "image": "ubuntu-24-04-x64",
            "backups": True,
            "ipv6": True,
            "monitoring": True,
            "tags": ["klingua-ai", "production"],
            "user_data": build_klingua_cloud_init_yaml(git_branch=git_branch),
        }
        if vpc_uuid:
            payload["vpc_uuid"] = vpc_uuid
        return self._request("POST", "/droplets", payload=payload, dry_run=dry_run)

    # ---- Compute: DigitalOcean Kubernetes (DOKS) ----
    def provision_doks_cluster(
        self,
        *,
        current_user: Any,
        name: str,
        region: str = "blr1",
        node_size: str = "s-4vcpu-8gb",
        node_count: int = 2,
        auto_scale: bool = True,
        min_nodes: int = 2,
        max_nodes: int = 4,
        k8s_version: str = "1.31.1-do.3",
        vpc_uuid: str = "",
        dry_run: bool = True,
    ) -> Dict[str, Any]:
        require_admin(current_user)
        payload: Dict[str, Any] = {
            "name": name.strip() or "klingua-ai-k8s",
            "region": region if region in DO_ALLOWED_REGIONS else "blr1",
            "version": k8s_version,
            "tags": ["klingua-ai", "doks"],
            "node_pools": [
                {
                    "name": "klingua-workers",
                    "size": node_size if node_size in DO_DROPLET_PRESETS else "s-4vcpu-8gb",
                    "count": max(1, int(node_count)),
                    "auto_scale": bool(auto_scale),
                    "min_nodes": max(1, int(min_nodes)),
                    "max_nodes": max(int(node_count), int(max_nodes)),
                    "tags": ["klingua-ai", "doks-node"],
                }
            ],
        }
        if vpc_uuid:
            payload["vpc_uuid"] = vpc_uuid
        return self._request("POST", "/kubernetes/clusters", payload=payload, dry_run=dry_run)

    # ---- CDN (Spaces Edge) & Cache Purge ----
    def provision_cdn_endpoint(
        self,
        *,
        current_user: Any,
        bucket_name: str,
        region: str = "blr1",
        ttl: int = 3600,
        custom_domain: str = "",
        dry_run: bool = True,
    ) -> Dict[str, Any]:
        require_admin(current_user)
        origin = f"{bucket_name.strip()}.{region}.digitaloceanspaces.com"
        payload: Dict[str, Any] = {"origin": origin, "ttl": max(60, int(ttl))}
        if custom_domain.strip():
            payload["custom_domain"] = custom_domain.strip()
        return self._request("POST", "/cdn/endpoints", payload=payload, dry_run=dry_run)

    def purge_cdn_cache(
        self,
        *,
        current_user: Any,
        endpoint_id: str,
        files: Sequence[str] = ("*",),
        dry_run: bool = True,
    ) -> Dict[str, Any]:
        require_admin(current_user)
        return self._request(
            "DELETE",
            f"/cdn/endpoints/{endpoint_id.strip()}/cache",
            payload={"files": list(files or ["*"])},
            dry_run=dry_run,
        )

    # ---- Cloud Load Balancer ----
    def provision_load_balancer(
        self,
        *,
        current_user: Any,
        name: str,
        region: str = "blr1",
        target_tag: str = "klingua-ai",
        dry_run: bool = True,
    ) -> Dict[str, Any]:
        require_admin(current_user)
        payload = {
            "name": name.strip() or "klingua-ai-lb",
            "region": region if region in DO_ALLOWED_REGIONS else "blr1",
            "tag": target_tag,
            "forwarding_rules": [
                {"entry_protocol": "http", "entry_port": 80, "target_protocol": "http", "target_port": 8501},
            ],
            "health_check": {
                "protocol": "http",
                "port": 8502,
                "path": "/api/health",
                "check_interval_seconds": 10,
                "response_timeout_seconds": 5,
                "unhealthy_threshold": 3,
                "healthy_threshold": 3,
            },
            "sticky_sessions": {"type": "cookies", "cookie_name": "KLINGUA_LB", "cookie_ttl_seconds": 3600},
        }
        return self._request("POST", "/load_balancers", payload=payload, dry_run=dry_run)

    # ---- VPC, Firewall, Reserved IP ----
    def provision_vpc(self, *, current_user: Any, name: str, region: str = "blr1", dry_run: bool = True) -> Dict[str, Any]:
        require_admin(current_user)
        return self._request("POST", "/vpcs", payload={"name": name.strip() or "klingua-ai-vpc", "region": region}, dry_run=dry_run)

    def provision_cloud_firewall(
        self,
        *,
        current_user: Any,
        name: str,
        target_tag: str = "klingua-ai",
        dry_run: bool = True,
    ) -> Dict[str, Any]:
        require_admin(current_user)
        payload = {
            "name": name.strip() or "klingua-ai-fw",
            "tags": [target_tag],
            "inbound_rules": [
                {"protocol": "tcp", "ports": "22", "sources": {"addresses": ["0.0.0.0/0", "::/0"]}},
                {"protocol": "tcp", "ports": "80", "sources": {"addresses": ["0.0.0.0/0", "::/0"]}},
                {"protocol": "tcp", "ports": "443", "sources": {"addresses": ["0.0.0.0/0", "::/0"]}},
            ],
            "outbound_rules": [
                {"protocol": "tcp", "ports": "0", "destinations": {"addresses": ["0.0.0.0/0", "::/0"]}},
                {"protocol": "udp", "ports": "0", "destinations": {"addresses": ["0.0.0.0/0", "::/0"]}},
            ],
        }
        return self._request("POST", "/firewalls", payload=payload, dry_run=dry_run)

    def provision_reserved_ip(self, *, current_user: Any, region: str = "blr1", dry_run: bool = True) -> Dict[str, Any]:
        require_admin(current_user)
        return self._request("POST", "/reserved_ips", payload={"region": region}, dry_run=dry_run)

    # ---- Managed PostgreSQL / Valkey, Container Registry, DNS ----
    def provision_managed_database(
        self,
        *,
        current_user: Any,
        name: str,
        engine: str = "pg",
        region: str = "blr1",
        size: str = "db-s-1vcpu-1gb",
        dry_run: bool = True,
    ) -> Dict[str, Any]:
        require_admin(current_user)
        version = "16" if engine == "pg" else "8"
        payload = {
            "name": name.strip() or f"klingua-{engine}",
            "engine": engine,
            "version": version,
            "region": region,
            "size": size,
            "num_nodes": 1,
            "tags": ["klingua-ai"],
        }
        return self._request("POST", "/databases", payload=payload, dry_run=dry_run)

    def provision_container_registry(self, *, current_user: Any, name: str, tier: str = "basic", dry_run: bool = True) -> Dict[str, Any]:
        require_admin(current_user)
        return self._request("POST", "/registry", payload={"name": name.strip() or "klingua-ai-reg", "subscription_tier_slug": tier}, dry_run=dry_run)

    def configure_dns_record(
        self,
        *,
        current_user: Any,
        domain: str,
        record_type: str = "A",
        name: str = "@",
        data: str = "",
        ttl: int = 300,
        dry_run: bool = True,
    ) -> Dict[str, Any]:
        require_admin(current_user)
        payload = {"type": record_type.upper(), "name": name.strip() or "@", "data": data.strip(), "ttl": max(30, int(ttl))}
        return self._request("POST", f"/domains/{domain.strip()}/records", payload=payload, dry_run=dry_run)

    # ---- 1-Click Full-Stack Production Blueprint ----
    def execute_full_stack_blueprint(
        self,
        *,
        current_user: Any,
        target_compute: str = "droplet",  # "droplet" | "doks"
        stack_name: str = "klingua-prod",
        region: str = "blr1",
        size_slug: str = "s-4vcpu-8gb",
        doks_nodes: int = 2,
        include_vpc: bool = True,
        include_firewall: bool = True,
        include_cdn: bool = True,
        spaces_bucket: str = "klingua-ai-assets",
        include_load_balancer: bool = False,
        include_pgvector: bool = False,
        custom_domain: str = "",
        dry_run: bool = True,
        confirm_billable: bool = False,
    ) -> Dict[str, Any]:
        """Executes an ordered, idempotent Full-Stack DigitalOcean provisioning blueprint."""
        require_admin(current_user)
        if not dry_run and not confirm_billable:
            return {
                "ok": False,
                "error": "Live billable provisioning requires explicit confirmation (confirm_billable=True).",
                "steps": [],
            }

        unit_cost = int((DO_DROPLET_PRESETS.get(size_slug) or {}).get("monthly_usd", 48))
        est_monthly_usd = unit_cost * (max(1, int(doks_nodes)) if target_compute == "doks" else 1)
        if include_load_balancer:
            est_monthly_usd += DO_SERVICE_MONTHLY_ESTIMATES["load_balancer"]
        if include_pgvector:
            est_monthly_usd += DO_SERVICE_MONTHLY_ESTIMATES["pgvector"]
        if include_cdn:
            est_monthly_usd += 5  # Spaces base

        steps: List[Dict[str, Any]] = []
        vpc_uuid = ""

        if include_vpc:
            r_vpc = self.provision_vpc(current_user=current_user, name=f"{stack_name}-vpc", region=region, dry_run=dry_run)
            steps.append({"step": "1. Private VPC", "ok": bool(r_vpc.get("ok")), "result": r_vpc})
            vpc_uuid = str(((r_vpc.get("data") or {}).get("vpc") or {}).get("id") or "")

        if include_firewall:
            r_fw = self.provision_cloud_firewall(current_user=current_user, name=f"{stack_name}-fw", target_tag="klingua-ai", dry_run=dry_run)
            steps.append({"step": "2. Cloud Firewall (22/80/443)", "ok": bool(r_fw.get("ok")), "result": r_fw})

        if target_compute == "doks":
            r_comp = self.provision_doks_cluster(
                current_user=current_user,
                name=f"{stack_name}-k8s",
                region=region,
                node_size=size_slug,
                node_count=doks_nodes,
                vpc_uuid=vpc_uuid,
                dry_run=dry_run,
            )
            steps.append({"step": f"3. Kubernetes Cluster (DOKS · {doks_nodes} nodes)", "ok": bool(r_comp.get("ok")), "result": r_comp})
        else:
            r_comp = self.provision_droplet_fullstack(
                current_user=current_user,
                name=f"{stack_name}-node",
                region=region,
                size=size_slug,
                vpc_uuid=vpc_uuid,
                dry_run=dry_run,
            )
            steps.append({"step": "3. Ubuntu Droplet + cloud-init Auto-Deploy", "ok": bool(r_comp.get("ok")), "result": r_comp})

        if include_pgvector:
            r_db = self.provision_managed_database(current_user=current_user, name=f"{stack_name}-pg", engine="pg", region=region, dry_run=dry_run)
            steps.append({"step": "4. Managed PostgreSQL 16 (pgvector)", "ok": bool(r_db.get("ok")), "result": r_db})

        if include_cdn and spaces_bucket.strip():
            r_cdn = self.provision_cdn_endpoint(current_user=current_user, bucket_name=spaces_bucket, region=region, dry_run=dry_run)
            steps.append({"step": "5. Spaces Edge CDN Endpoint", "ok": bool(r_cdn.get("ok")), "result": r_cdn})

        if include_load_balancer:
            r_lb = self.provision_load_balancer(current_user=current_user, name=f"{stack_name}-lb", region=region, dry_run=dry_run)
            steps.append({"step": "6. Cloud Load Balancer (:80 -> :8501)", "ok": bool(r_lb.get("ok")), "result": r_lb})

        if custom_domain.strip():
            r_dns = self.configure_dns_record(
                current_user=current_user,
                domain=custom_domain.strip(),
                record_type="A",
                name="@",
                data="127.0.0.1" if dry_run else "PENDING_IP",
                dry_run=dry_run,
            )
            steps.append({"step": f"7. DNS A-Record ({custom_domain.strip()})", "ok": bool(r_dns.get("ok")), "result": r_dns})

        all_ok = all(s["ok"] for s in steps)
        return {
            "ok": all_ok,
            "dry_run": dry_run,
            "estimated_monthly_usd": est_monthly_usd,
            "steps": steps,
        }

    # ---- Ephemeral H100 GPU Fleet Lifecycle & 4-Check Verified Destroy ----
    def resolve_snapshot_by_name(
        self,
        *,
        current_user: Any,
        exact_name: str = DEFAULT_H100_SNAPSHOT_NAME,
    ) -> Dict[str, Any]:
        """
        Resolves a DigitalOcean Droplet snapshot strictly by exact name equality.
        Fails closed (raises LookupError on 0 matches or RuntimeError on >1 matches)
        so `...-nyc` vs `...-nyc2` ambiguity can never boot the wrong snapshot.
        """
        require_admin(current_user)
        target_name = (exact_name or "").strip()
        if not target_name:
            raise ValueError("Snapshot exact_name must not be empty.")

        all_snaps: List[Dict[str, Any]] = []
        for page in range(1, 11):
            res = self._request("GET", f"/snapshots?resource_type=droplet&per_page=200&page={page}")
            if not res.get("ok"):
                raise RuntimeError(
                    f"Failed to query DigitalOcean droplet snapshots (HTTP {res.get('status')}): {res.get('error')}"
                )
            batch = list((res.get("data") or {}).get("snapshots") or [])
            all_snaps.extend(batch)
            links = ((res.get("data") or {}).get("links") or {}).get("pages") or {}
            if not batch or not links.get("next"):
                break

        matches = [s for s in all_snaps if str(s.get("name") or "") == target_name]
        if len(matches) == 0:
            available = [str(s.get("name") or "") for s in all_snaps[:15]]
            raise LookupError(
                f"Snapshot exact-match failed: 0 droplet snapshots named '{target_name}' "
                f"(available: {available})."
            )
        if len(matches) > 1:
            ids = [str(s.get("id") or "") for s in matches]
            raise RuntimeError(
                f"Snapshot ambiguity error: {len(matches)} droplet snapshots share exact name "
                f"'{target_name}' (ids={ids}). Refuse to guess."
            )
        return dict(matches[0])

    def ensure_tag_exists(
        self,
        *,
        current_user: Any,
        tag_name: str = EPHEMERAL_GPU_TAG,
        dry_run: bool = False,
    ) -> Dict[str, Any]:
        """Idempotently ensures a DigitalOcean tag exists before droplet provisioning."""
        require_admin(current_user)
        clean_tag = (tag_name or "").strip()
        if not clean_tag:
            raise ValueError("tag_name must not be empty.")
        if dry_run:
            return self._request("POST", "/tags", payload={"name": clean_tag}, dry_run=True)
        chk = self._request("GET", f"/tags/{clean_tag}")
        if chk.get("ok"):
            return {"ok": True, "status": int(chk.get("status") or 200), "created": False, "tag": clean_tag}
        created = self._request("POST", "/tags", payload={"name": clean_tag})
        if created.get("ok") or int(created.get("status") or 0) == 422:
            return {"ok": True, "status": int(created.get("status") or 201), "created": True, "tag": clean_tag}
        return created

    def get_droplet(self, *, current_user: Any, droplet_id: Any) -> Dict[str, Any]:
        """Fetches a single Droplet record by numeric ID."""
        require_admin(current_user)
        clean_id = str(droplet_id or "").strip()
        if not clean_id.isdigit():
            raise ValueError(f"Invalid numeric droplet_id: {clean_id!r}")
        return self._request("GET", f"/droplets/{clean_id}")

    def list_ephemeral_gpu_droplets(
        self,
        *,
        current_user: Any,
        tag_name: str = EPHEMERAL_GPU_TAG,
    ) -> List[Dict[str, Any]]:
        """Lists all active/booting Droplets carrying the `klingua-ephemeral-gpu` tag."""
        require_admin(current_user)
        clean_tag = (tag_name or EPHEMERAL_GPU_TAG).strip()
        res = self._request("GET", f"/droplets?tag_name={clean_tag}&per_page=50")
        if not res.get("ok"):
            raise RuntimeError(
                f"Failed to list ephemeral GPU droplets (HTTP {res.get('status')}): {res.get('error')}"
            )
        return list((res.get("data") or {}).get("droplets") or [])

    def create_ephemeral_gpu_droplet(
        self,
        *,
        current_user: Any,
        name: str,
        snapshot_id: Any,
        ssh_keys: Sequence[Any],
        region: str = "nyc2",
        size_slug: str = DEFAULT_H100_SIZE_SLUG,
        vpc_uuid: str = "",
        extra_tags: Sequence[str] = (),
        dry_run: bool = False,
    ) -> Dict[str, Any]:
        """
        Provisions an ephemeral GPU worker Droplet from a verified Golden Snapshot ID.
        Enforces `klingua-ephemeral-gpu-` name prefix, `klingua-ephemeral-gpu` tag,
        and non-empty `ssh_keys` so DO never triggers a root-password email reset.
        """
        require_admin(current_user)
        clean_name = (name or "").strip()
        if not clean_name.startswith(EPHEMERAL_GPU_NAME_PREFIX):
            raise ValueError(
                f"Ephemeral GPU droplet name must start with '{EPHEMERAL_GPU_NAME_PREFIX}' (got {clean_name!r})."
            )
        clean_snap = str(snapshot_id or "").strip()
        if not clean_snap.isdigit():
            raise ValueError(f"snapshot_id must be numeric (got {clean_snap!r}).")
        key_list = [k for k in (ssh_keys or []) if str(k or "").strip()]
        if not key_list:
            raise ValueError("At least one registered SSH key ID or fingerprint is required in ssh_keys.")
        if region not in DO_ALLOWED_REGIONS:
            raise ValueError(f"Region {region!r} is not in DO_ALLOWED_REGIONS.")
        if size_slug not in DO_DROPLET_PRESETS:
            raise ValueError(f"Size slug {size_slug!r} is not in DO_DROPLET_PRESETS.")

        tags = [EPHEMERAL_GPU_TAG]
        for t in (extra_tags or ()):
            ct = str(t or "").strip()
            if ct and ct not in tags:
                tags.append(ct)

        payload: Dict[str, Any] = {
            "name": clean_name,
            "region": region,
            "size": size_slug,
            "image": int(clean_snap),
            "ssh_keys": key_list,
            "backups": False,
            "ipv6": False,
            "monitoring": True,
            "tags": tags,
        }
        if vpc_uuid.strip():
            payload["vpc_uuid"] = vpc_uuid.strip()
        return self._request("POST", "/droplets", payload=payload, dry_run=dry_run)

    def destroy_droplet_verified(
        self,
        *,
        current_user: Any,
        droplet_id: Any,
        node1_droplet_id: Any,
        node1_ip: str = DEFAULT_NODE1_PUBLIC_IP,
        nyayaflow_droplet_id: Any = "",
        nyayaflow_server_host: str = "",
        dry_run: bool = False,
    ) -> Dict[str, Any]:
        """
        4-Check Hard Safety Gate before issuing `DELETE /v2/droplets/{id}`:
          1. Fails closed if `node1_droplet_id` is empty/non-numeric or equals `droplet_id`.
          2. `GET /v2/droplets/{id}` (treats HTTP 404 as idempotent `already_gone=True` success).
          3. Verifies live droplet record satisfies ALL 4 guards:
             - Tag `klingua-ephemeral-gpu` is present.
             - ID != `node1_droplet_id` AND `node1_ip` is NOT in `networks.v4[*].ip_address`.
             - ID != `nyayaflow_droplet_id` AND `nyayaflow_server_host` is NOT in `networks.v4[*].ip_address`.
             - Name starts with `klingua-ephemeral-gpu-`.
          4. Issues `DELETE /v2/droplets/{id}` (treating HTTP 204 or 404 as clean destroyed success).
        """
        require_admin(current_user)
        clean_target_id = str(droplet_id or "").strip()
        if not clean_target_id.isdigit():
            raise ValueError(f"Refusing DELETE: target droplet_id must be numeric (got {clean_target_id!r}).")

        clean_node1_id = str(node1_droplet_id or "").strip()
        if not clean_node1_id.isdigit():
            raise ValueError(
                "Refusing DELETE (fail-closed): node1_droplet_id is required and must be numeric."
            )

        clean_node1_ip = (node1_ip or "").strip()
        if not clean_node1_ip:
            logger.warning(
                "DELETE safety gate: LOCALAI_NODE1_PUBLIC_IP is not set, so the Node 1 IP check is OFF "
                "(droplet-id, tag, name and NyayaFlow guards still apply). Set it in the service environment."
            )
        clean_nyaya_id = str(nyayaflow_droplet_id or "").strip()
        clean_nyaya_host = (nyayaflow_server_host or "").strip()

        if clean_target_id == clean_node1_id:
            raise PermissionError(
                f"SAFETY GATE BLOCKED DELETE: target droplet_id {clean_target_id} matches Node 1 controller ID!"
            )
        if clean_nyaya_id and clean_target_id == clean_nyaya_id:
            raise PermissionError(
                f"SAFETY GATE BLOCKED DELETE: target droplet_id {clean_target_id} matches NyayaFlow Node 3 ID!"
            )

        inspect_res = self._request("GET", f"/droplets/{clean_target_id}")
        if int(inspect_res.get("status") or 0) == 404:
            return {
                "ok": True,
                "status": 404,
                "droplet_id": clean_target_id,
                "already_gone": True,
                "dry_run": dry_run,
            }
        if not inspect_res.get("ok"):
            raise RuntimeError(
                f"Refusing DELETE: pre-delete GET /droplets/{clean_target_id} failed "
                f"(HTTP {inspect_res.get('status')}): {inspect_res.get('error')}"
            )

        droplet = (inspect_res.get("data") or {}).get("droplet") or {}
        live_id = str(droplet.get("id") or "").strip()
        live_name = str(droplet.get("name") or "").strip()
        live_tags = {str(t) for t in (droplet.get("tags") or [])}
        v4_ips = extract_droplet_ipv4_set(droplet)

        if EPHEMERAL_GPU_TAG not in live_tags:
            raise PermissionError(
                f"SAFETY GATE BLOCKED DELETE on droplet {clean_target_id} ({live_name!r}): "
                f"missing required tag '{EPHEMERAL_GPU_TAG}' (tags={sorted(live_tags)})."
            )
        if live_id == clean_node1_id or (clean_node1_ip and clean_node1_ip in v4_ips):
            raise PermissionError(
                f"SAFETY GATE BLOCKED DELETE on droplet {clean_target_id} ({live_name!r}): "
                f"matches protected Node 1 controller (id={live_id}, ips={sorted(v4_ips)})."
            )
        if (
            (clean_nyaya_id and live_id == clean_nyaya_id)
            or (clean_nyaya_host and clean_nyaya_host in v4_ips)
            or bool(live_tags & NYAYAFLOW_PROTECTED_TAGS)
            or live_name == NYAYAFLOW_NODE3_NAME
        ):
            raise PermissionError(
                f"SAFETY GATE BLOCKED DELETE on droplet {clean_target_id} ({live_name!r}): "
                f"matches protected NyayaFlow Node 3 (id={live_id}, tags={sorted(live_tags)}, ips={sorted(v4_ips)})."
            )
        if not live_name.startswith(EPHEMERAL_GPU_NAME_PREFIX):
            raise PermissionError(
                f"SAFETY GATE BLOCKED DELETE on droplet {clean_target_id}: "
                f"name {live_name!r} does not start with '{EPHEMERAL_GPU_NAME_PREFIX}'."
            )

        if dry_run:
            return {
                "ok": True,
                "dry_run": True,
                "status": 200,
                "droplet_id": clean_target_id,
                "verified_name": live_name,
                "verified_ips": sorted(v4_ips),
            }

        del_res = self._request("DELETE", f"/droplets/{clean_target_id}")
        del_status = int(del_res.get("status") or 0)
        if del_res.get("ok") or del_status in (204, 404):
            return {
                "ok": True,
                "status": del_status or 204,
                "droplet_id": clean_target_id,
                "already_gone": del_status == 404,
                "verified_name": live_name,
                "verified_ips": sorted(v4_ips),
            }
        raise RuntimeError(
            f"DELETE /droplets/{clean_target_id} failed (HTTP {del_status}): {del_res.get('error')}"
        )

    # ---- Dedicated NyayaFlow AI Server (Node 3) Create / Start / Stop ----
    def find_nyayaflow_droplet(
        self,
        *,
        current_user: Any,
        tag_name: str = NYAYAFLOW_NODE3_TAG,
        exact_name: str = NYAYAFLOW_NODE3_NAME,
    ) -> Optional[Dict[str, Any]]:
        """Finds the persistent Dedicated NyayaFlow Node 3 Droplet by tag (`NAYAY`) or exact name."""
        require_admin(current_user)
        res = self._request("GET", "/droplets?per_page=100")
        if not res.get("ok"):
            raise RuntimeError(f"Failed to query DigitalOcean droplets (HTTP {res.get('status')}): {res.get('error')}")
        droplets = list((res.get("data") or {}).get("droplets") or [])
        for d in droplets:
            d_tags = {str(t) for t in (d.get("tags") or [])}
            if tag_name in d_tags or str(d.get("name") or "") == exact_name:
                return dict(d)
        return None

    def latest_nyayaflow_snapshot_id(self, *, current_user: Any) -> Optional[int]:
        """Newest NyayaFlow Node 3 snapshot, or None. Raises when the list cannot be read."""
        require_admin(current_user)
        res = self._request("GET", "/snapshots?resource_type=droplet&per_page=200")
        if not res.get("ok"):
            raise RuntimeError(f"Failed to list snapshots (HTTP {res.get('status')}): {res.get('error')}")
        ours = [
            s for s in ((res.get("data") or {}).get("snapshots") or [])
            if str(s.get("name") or "").startswith(NYAYAFLOW_SNAPSHOT_PREFIXES)
        ]
        if not ours:
            return None
        return int(max(ours, key=lambda s: str(s.get("created_at") or ""))["id"])

    def snapshot_nyayaflow_droplet(
        self,
        *,
        current_user: Any,
        droplet_id: Any,
        name: str,
        poll_seconds: float = 10.0,
        timeout_seconds: float = 1800.0,
    ) -> int:
        """Snapshots Node 3 and returns the snapshot id only once DigitalOcean lists it. Raises otherwise."""
        require_admin(current_user)
        clean_id = str(droplet_id or "").strip()
        if not clean_id.isdigit():
            raise ValueError(f"Invalid numeric droplet_id: {clean_id!r}")
        res = self._request("POST", f"/droplets/{clean_id}/actions", payload={"type": "snapshot", "name": name})
        if not res.get("ok"):
            raise RuntimeError(f"Snapshot request failed (HTTP {res.get('status')}): {res.get('error')}")
        action_id = ((res.get("data") or {}).get("action") or {}).get("id")
        deadline = time.monotonic() + timeout_seconds
        status = "in-progress"
        while status == "in-progress" and time.monotonic() < deadline:
            time.sleep(poll_seconds)
            got = self._request("GET", f"/actions/{action_id}")
            status = str(((got.get("data") or {}).get("action") or {}).get("status") or "in-progress")
        if status != "completed":
            raise RuntimeError(f"Snapshot did not complete (status={status})")
        listed = self._request("GET", f"/droplets/{clean_id}/snapshots")
        for snap in ((listed.get("data") or {}).get("snapshots") or []):
            if str(snap.get("name") or "") == name:
                return int(snap["id"])
        raise RuntimeError("Snapshot completed but is not listed for the droplet")

    def delete_nyayaflow_droplet(
        self,
        *,
        current_user: Any,
        droplet_id: Any,
        snapshot_id: int,
        node1_droplet_id: Any = None,
    ) -> Dict[str, Any]:
        """
        The only path that deletes Node 3, and only with a listed snapshot of that same droplet.
        Fails closed for the controller, an unconfigured controller id, or a droplet without the NyayaFlow tag.
        """
        require_admin(current_user)
        clean_id = str(droplet_id or "").strip()
        clean_n1 = resolve_node1_droplet_id(node1_droplet_id)
        if not clean_id.isdigit() or not clean_n1.isdigit() or clean_id == clean_n1:
            raise PermissionError("Refusing delete: the droplet or protected Node 1 id is invalid.")
        got = self._request("GET", f"/droplets/{clean_id}")
        droplet = (got.get("data") or {}).get("droplet") or {}
        if NYAYAFLOW_NODE3_TAG not in (droplet.get("tags") or []):
            raise PermissionError("Refusing delete: the droplet does not carry the NyayaFlow tag.")
        listed = self._request("GET", f"/droplets/{clean_id}/snapshots")
        ids = {int(s["id"]) for s in ((listed.get("data") or {}).get("snapshots") or [])}
        if int(snapshot_id) not in ids:
            raise PermissionError("Refusing delete: no verified snapshot of this droplet.")
        res = self._request("DELETE", f"/droplets/{clean_id}")
        if not res.get("ok") and int(res.get("status") or 0) not in (204, 404):
            raise RuntimeError(f"Delete failed (HTTP {res.get('status')}): {res.get('error')}")
        return res

    def ensure_nyayaflow_droplet(
        self,
        *,
        current_user: Any,
        blueprint: Optional[Dict[str, Any]] = None,
        dry_run: bool = False,
    ) -> Dict[str, Any]:
        """
        Idempotently returns the existing `NAYAY` Droplet or provisions it using the exact
        `NYAYAFLOW_NODE3_BLUEPRINT` (`blr1`, `s-2vcpu-2gb-amd`, `ubuntu-24-04-x64`) plus the SSH keys and VPC from
        `LOCALAI_FLEET_SSH_KEY_IDS` / `LOCALAI_NYAYAFLOW_VPC_UUID`. Creation fails closed when either is missing.
        """
        require_admin(current_user)
        spec = build_nyayaflow_node3_blueprint()
        if blueprint:
            spec.update(blueprint)
        if not dry_run:
            existing = self.find_nyayaflow_droplet(
                current_user=current_user,
                tag_name=str((spec.get("tags") or [NYAYAFLOW_NODE3_TAG])[0]),
                exact_name=str(spec.get("name") or NYAYAFLOW_NODE3_NAME),
            )
            if existing is not None:
                return {"ok": True, "created": False, "status": 200, "droplet": existing}
            if not [k for k in (spec.get("ssh_keys") or []) if str(k).strip()]:
                raise ValueError(
                    "Refusing to create NyayaFlow Node 3: no SSH keys configured (a droplet without keys gets a root "
                    "password by email). Set LOCALAI_FLEET_SSH_KEY_IDS (see scripts/fleet.env.example)."
                )
            if not str(spec.get("vpc_uuid") or "").strip():
                raise ValueError(
                    "Refusing to create NyayaFlow Node 3: LOCALAI_NYAYAFLOW_VPC_UUID is not set (it would land in the "
                    "region's default VPC, away from the controller). See scripts/fleet.env.example."
                )
            # Rebuild from the last snapshot so cases stored on the previous droplet come back.
            if not (blueprint or {}).get("image"):
                snapshot_id = self.latest_nyayaflow_snapshot_id(current_user=current_user)
                if snapshot_id:
                    spec["image"] = snapshot_id
            for tg in (spec.get("tags") or [NYAYAFLOW_NODE3_TAG]):
                self.ensure_tag_exists(current_user=current_user, tag_name=str(tg))

        create_res = self._request("POST", "/droplets", payload=spec, dry_run=dry_run)
        if dry_run:
            return create_res
        if not create_res.get("ok"):
            raise RuntimeError(
                f"Failed to create NyayaFlow Node 3 droplet (HTTP {create_res.get('status')}): {create_res.get('error')}"
            )
        return {
            "ok": True,
            "created": True,
            "status": int(create_res.get("status") or 202),
            "droplet": dict((create_res.get("data") or {}).get("droplet") or {}),
        }

    def power_action_nyayaflow_droplet(
        self,
        *,
        current_user: Any,
        droplet_id: Any,
        action_type: str,
        node1_droplet_id: Any = None,
        dry_run: bool = False,
    ) -> Dict[str, Any]:
        """
        Executes `power_on`, `shutdown`, or `power_off` on the Dedicated NyayaFlow Node 3 Droplet.
        Hard-blocks any power action against the protected Node 1 controller (`LOCALAI_NODE1_DROPLET_ID`).
        `shutdown`/`power_off` fail closed when the protected id is not configured.
        """
        require_admin(current_user)
        clean_id = str(droplet_id or "").strip()
        if not clean_id.isdigit():
            raise ValueError(f"Invalid numeric droplet_id: {clean_id!r}")
        clean_n1 = resolve_node1_droplet_id(node1_droplet_id)
        if clean_n1 and not clean_n1.isdigit():
            raise PermissionError("Refusing power action: the protected Node 1 droplet id is not numeric.")
        if clean_n1 and clean_id == clean_n1:
            raise PermissionError(f"Refusing power action {action_type!r} on protected Node 1 controller ({clean_id})!")
        clean_act = (action_type or "").strip().lower()
        if clean_act not in ("power_on", "power_off", "shutdown"):
            raise ValueError(f"Unsupported NyayaFlow power action: {action_type!r}")
        if clean_act in ("power_off", "shutdown") and not clean_n1:
            raise PermissionError(
                f"Refusing {clean_act!r} (fail-closed): the protected Node 1 droplet id is not configured. "
                "Set LOCALAI_NODE1_DROPLET_ID (see scripts/fleet.env.example)."
            )
        return self._request(
            "POST",
            f"/droplets/{clean_id}/actions",
            payload={"type": clean_act},
            dry_run=dry_run,
        )
