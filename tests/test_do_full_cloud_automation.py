"""
tests/test_do_full_cloud_automation.py
--------------------------------------
Offline verification of the DigitalOcean REST v2 API Client & 1-Click Full-Stack
Provisioning Blueprint Engine (Droplets + cloud-init, DOKS Kubernetes, Spaces CDN + Purge,
Load Balancers, VPCs, Cloud Firewalls, Managed PG16, DOCR, DNS, Admin RBAC & Dry-Run safety).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pytest

from services.auth_db import AuthError
from services.do_api_client import (
    DigitalOceanAPIClient,
    build_klingua_cloud_init_yaml,
    build_klingua_dockerfile,
    build_klingua_k8s_manifests_yaml,
)


def _admin() -> Any:
    return type("Admin", (), {"role": "admin", "user_id": "adm_1", "username": "admin", "tenant_id": "t1"})()


def _member() -> Any:
    return type("Member", (), {"role": "member", "user_id": "usr_1", "username": "user", "tenant_id": "t1"})()


def test_non_admin_is_blocked_from_all_do_api_operations() -> None:
    client = DigitalOceanAPIClient(api_token="dop_v1_test")
    with pytest.raises(AuthError):
        client.fetch_full_inventory(current_user=_member())
    with pytest.raises(AuthError):
        client.execute_full_stack_blueprint(current_user=_member(), dry_run=True)


def test_dry_run_blueprint_never_calls_network_and_computes_monthly_cost() -> None:
    called: List[str] = []

    def _fail_http(*_a: Any, **_kw: Any) -> Dict[str, Any]:
        called.append("LIVE")
        raise AssertionError("Dry-run must never make HTTP calls!")

    client = DigitalOceanAPIClient(api_token="dop_v1_test", http_fn=_fail_http)
    res = client.execute_full_stack_blueprint(
        current_user=_admin(),
        target_compute="doks",
        stack_name="klingua-k8s",
        region="blr1",
        size_slug="s-4vcpu-8gb",
        doks_nodes=2,
        include_vpc=True,
        include_firewall=True,
        include_cdn=True,
        spaces_bucket="klingua-assets",
        include_load_balancer=True,
        include_pgvector=True,
        custom_domain="app.klingua.in",
        dry_run=True,
    )
    assert res["ok"] is True
    assert res["dry_run"] is True
    assert called == []
    assert len(res["steps"]) == 7
    # 2 * $48 (DOKS nodes) + $12 (LB) + $15 (PG16) + $5 (Spaces CDN) = $128/mo
    assert res["estimated_monthly_usd"] == 128


def test_live_blueprint_requires_confirm_billable_and_calls_do_v2_apis() -> None:
    calls: List[tuple[str, str]] = []

    def _mock_http(method: str, url: str, headers: Dict[str, str], body: Optional[bytes], timeout: float) -> Dict[str, Any]:
        calls.append((method, url))
        if "/vpcs" in url:
            return {"ok": True, "status": 201, "data": {"vpc": {"id": "vpc-123"}}}
        return {"ok": True, "status": 201, "data": {"id": "ok-1"}}

    client = DigitalOceanAPIClient(api_token="dop_v1_secret_xyz", http_fn=_mock_http)

    # Blocked without confirm_billable=True
    blocked = client.execute_full_stack_blueprint(current_user=_admin(), dry_run=False, confirm_billable=False)
    assert blocked["ok"] is False
    assert calls == []

    # Executes full Droplet + VPC + Firewall + CDN + Load Balancer stack when confirmed
    live = client.execute_full_stack_blueprint(
        current_user=_admin(),
        target_compute="droplet",
        stack_name="klingua-prod",
        region="blr1",
        include_vpc=True,
        include_firewall=True,
        include_cdn=True,
        include_load_balancer=True,
        dry_run=False,
        confirm_billable=True,
    )
    assert live["ok"] is True
    urls = [u for _, u in calls]
    assert any(u.endswith("/v2/vpcs") for u in urls)
    assert any(u.endswith("/v2/firewalls") for u in urls)
    assert any(u.endswith("/v2/droplets") for u in urls)
    assert any(u.endswith("/v2/cdn/endpoints") for u in urls)
    assert any(u.endswith("/v2/load_balancers") for u in urls)

    # CDN cache purge & inventory endpoints
    purge = client.purge_cdn_cache(current_user=_admin(), endpoint_id="cdn-99", dry_run=False)
    assert purge["ok"] is True
    assert any("/cdn/endpoints/cdn-99/cache" in u for _, u in calls)


def test_generated_cloud_init_k8s_and_dockerfile_artifacts() -> None:
    ci = build_klingua_cloud_init_yaml()
    assert "#cloud-config" in ci and "localai-streamlit" in ci and "fonts-noto" in ci
    k8s = build_klingua_k8s_manifests_yaml(replicas=3)
    assert "kind: Deployment" in k8s and "replicas: 3" in k8s and "/api/health" in k8s
    df = build_klingua_dockerfile()
    assert "FROM python:3.12-slim" in df and "streamlit run web_app.py" in df
