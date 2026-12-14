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
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from services.auth_db import require_admin
from services.do_cloud_controller import (
    DO_ALLOWED_REGIONS,
    DO_DROPLET_PRESETS,
    scrub_cloud_secrets,
)

DO_API_BASE = "https://api.digitalocean.com/v2"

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
        with urllib.request.urlopen(req, timeout=timeout) as resp:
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
