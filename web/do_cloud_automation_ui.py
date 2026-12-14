"""
web/do_cloud_automation_ui.py
-----------------------------
4-Subtab DigitalOcean Full-Stack Cloud Control Center for Admin & Governance:
  1. 📡 Live Inventory Dashboard (Droplets, DOKS Kubernetes, Load Balancers, CDN, Firewalls, VPCs, DBs, Reserved IPs)
  2. 🚀 1-Click Full-Stack Provisioning Blueprint (New Droplet + cloud-init OR Kubernetes DOKS + Firewall/CDN/LB/VPC/DB/DNS)
  3. 🛠️ Individual Services (Spaces Edge CDN + Cache Purge, Load Balancer, Firewall, VPC, Reserved IP, DOCR, DNS)
  4. 📄 Generated Deployment Artifacts (cloud-init.yaml, k8s-klingua-deployment.yaml, Dockerfile)

100% pure-Python + Streamlit — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import json
from typing import Any, Optional

from services.do_api_client import (
    DigitalOceanAPIClient,
    build_klingua_cloud_init_yaml,
    build_klingua_dockerfile,
    build_klingua_k8s_manifests_yaml,
)
from services.do_cloud_controller import DO_ALLOWED_REGIONS, DO_DROPLET_PRESETS


def render_do_full_cloud_automation_panel(
    st: Any,
    *,
    current_user: Any,
    do_api_token: str = "",
) -> None:
    """Renders the 4-subtab DigitalOcean Full-Stack API Automation panel inside Admin & Governance."""
    eff_token = (do_api_token or "").strip()
    if not eff_token:
        try:
            from services.runtime_secrets import get_runtime_secrets_service
            eff_token, _ = get_runtime_secrets_service().resolve("do_personal_access_token", require_enabled=True)
        except Exception:
            eff_token = ""

    client = DigitalOceanAPIClient(api_token=eff_token)

    st.markdown("#### 🌐 DigitalOcean Full-Stack API Automation (Droplets, Kubernetes DOKS, CDN, Load Balancers, Firewalls & DNS)")
    tabs = st.tabs([
        "📡 Live DO Inventory",
        "🚀 1-Click Full-Stack Blueprint",
        "🛠️ CDN / LB / Firewall / DNS / DOCR",
        "📄 Cloud-Init, K8s & Docker Artifacts",
    ])

    # ---- Tab 1: Live Inventory Dashboard ----
    with tabs[0]:
        if st.button("🔄 Refresh Live DigitalOcean Inventory (All APIs)", type="primary", key="do_api_inv_refresh"):
            if not eff_token:
                st.warning("Paste your DigitalOcean API Token above (or save it in Admin Credential Vault) to query live inventory.")
            else:
                with st.spinner("Querying DigitalOcean v2 APIs (Droplets, DOKS, LBs, CDN, Firewalls, VPCs, DBs, Reserved IPs)..."):
                    st.session_state["do_live_inventory_cache"] = client.fetch_full_inventory(current_user=current_user)

        inv = st.session_state.get("do_live_inventory_cache")
        if isinstance(inv, dict):
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Droplets", len(inv.get("droplets") or []))
            m2.metric("Kubernetes (DOKS)", len(inv.get("kubernetes_clusters") or []))
            m3.metric("CDN Endpoints", len(inv.get("cdn_endpoints") or []))
            m4.metric("Firewalls / LBs", f"{len(inv.get('firewalls') or [])} / {len(inv.get('load_balancers') or [])}")

            if inv.get("droplets"):
                st.markdown("**Active Droplets**")
                st.dataframe(
                    [
                        {
                            "ID": d.get("id"),
                            "Name": d.get("name"),
                            "Region": (d.get("region") or {}).get("slug"),
                            "Size": d.get("size_slug"),
                            "Status": d.get("status"),
                            "IPv4": next((n.get("ip_address") for n in (d.get("networks") or {}).get("v4", []) if n.get("type") == "public"), ""),
                        }
                        for d in inv["droplets"]
                    ],
                    width="stretch",
                    hide_index=True,
                )
            if inv.get("kubernetes_clusters"):
                st.markdown("**Kubernetes Clusters (DOKS)**")
                st.dataframe(
                    [{"ID": k.get("id"), "Name": k.get("name"), "Region": k.get("region"), "Version": k.get("version"), "Status": (k.get("status") or {}).get("state")} for k in inv["kubernetes_clusters"]],
                    width="stretch",
                    hide_index=True,
                )
            if inv.get("cdn_endpoints"):
                st.markdown("**Spaces Edge CDN Endpoints**")
                st.dataframe(
                    [{"ID": c.get("id"), "Origin": c.get("origin"), "Endpoint": c.get("endpoint"), "TTL": c.get("ttl")} for c in inv["cdn_endpoints"]],
                    width="stretch",
                    hide_index=True,
                )
            if inv.get("errors"):
                with st.expander("⚠️ Partial API Notices", expanded=False):
                    st.json(inv["errors"])

    # ---- Tab 2: 1-Click Full-Stack Provisioning Blueprint ----
    with tabs[1]:
        bp1, bp2, bp3 = st.columns([1.4, 1.3, 1.3])
        with bp1:
            bp_compute = st.radio(
                "Deployment Target",
                options=["droplet", "doks"],
                format_func=lambda x: "🖥️ Ubuntu Droplet (Auto cloud-init)" if x == "droplet" else "☸️ DigitalOcean Kubernetes (DOKS)",
                key="do_bp_compute",
            )
            bp_name = st.text_input("Stack Name Prefix", value="klingua-prod", key="do_bp_name")
        with bp2:
            bp_region = st.selectbox("Region", options=list(DO_ALLOWED_REGIONS.keys()), format_func=lambda r: DO_ALLOWED_REGIONS[r], key="do_bp_region")
            bp_size = st.selectbox("Compute Preset", options=list(DO_DROPLET_PRESETS.keys()), index=1, format_func=lambda s: f"{DO_DROPLET_PRESETS[s]['label']} (~${DO_DROPLET_PRESETS[s]['monthly_usd']}/mo)", key="do_bp_size")
        with bp3:
            bp_nodes = st.number_input("DOKS Worker Nodes", min_value=1, max_value=10, value=2, disabled=(bp_compute != "doks"), key="do_bp_nodes")
            bp_bucket = st.text_input("Spaces Bucket (for CDN)", value="klingua-ai-assets", key="do_bp_bucket")
            bp_domain = st.text_input("Custom Domain (optional DNS)", value="", placeholder="app.yourdomain.com", key="do_bp_domain")

        a1, a2, a3, a4, a5 = st.columns(5)
        inc_vpc = a1.checkbox("🔒 Private VPC", value=True, key="do_bp_vpc")
        inc_fw = a2.checkbox("🛡️ Cloud Firewall", value=True, key="do_bp_fw")
        inc_cdn = a3.checkbox("🌐 Spaces CDN", value=True, key="do_bp_cdn")
        inc_lb = a4.checkbox("⚖️ Load Balancer", value=False, key="do_bp_lb")
        inc_pg = a5.checkbox("🐘 Managed PG16", value=False, key="do_bp_pg")

        s1, s2 = st.columns([1.4, 1.6])
        bp_dry = s1.checkbox("🧪 Dry-Run Plan Preview (Safe — $0 Billing)", value=True, key="do_bp_dry")
        bp_confirm = s2.checkbox("💳 Confirm Live Billable Provisioning", value=False, disabled=bp_dry, key="do_bp_confirm")

        if st.button(
            "🚀 Run Full-Stack Blueprint (" + ("DRY-RUN" if bp_dry else "LIVE PROVISION") + ")",
            type="primary",
            width="stretch",
            disabled=(not bp_dry and not bp_confirm),
            key="do_bp_run_btn",
        ):
            with st.status("☁️ Executing DigitalOcean Full-Stack Blueprint...", expanded=True) as _st_bp:
                bp_res = client.execute_full_stack_blueprint(
                    current_user=current_user,
                    target_compute=bp_compute,
                    stack_name=bp_name,
                    region=bp_region,
                    size_slug=bp_size,
                    doks_nodes=int(bp_nodes),
                    include_vpc=inc_vpc,
                    include_firewall=inc_fw,
                    include_cdn=inc_cdn,
                    spaces_bucket=bp_bucket,
                    include_load_balancer=inc_lb,
                    include_pgvector=inc_pg,
                    custom_domain=bp_domain,
                    dry_run=bp_dry,
                    confirm_billable=bp_confirm,
                )
                for step_row in bp_res.get("steps") or []:
                    ico = "✅" if step_row["ok"] else "❌"
                    st.write(f"{ico} **{step_row['step']}**")
                _st_bp.update(
                    label=f"{'✅ Blueprint Complete' if bp_res.get('ok') else '⚠️ Blueprint Finished with Notices'} (Est. ~${bp_res.get('estimated_monthly_usd', 0)}/mo)",
                    state="complete" if bp_res.get("ok") else "error",
                )
            with st.expander("📋 Detailed DigitalOcean API Payloads / Responses", expanded=False):
                st.json(bp_res)

    # ---- Tab 3: Individual Services (CDN, Purge, LB, Firewall, DOCR, DNS) ----
    with tabs[2]:
        svc_act = st.selectbox(
            "Select Individual DigitalOcean Service Action",
            options=["provision_cdn", "purge_cdn", "provision_lb", "provision_fw", "provision_docr", "configure_dns"],
            format_func=lambda k: {
                "provision_cdn": "🌐 Create Spaces Edge CDN Endpoint",
                "purge_cdn": "🧹 Purge Global CDN Cache",
                "provision_lb": "⚖️ Provision Cloud Load Balancer (:80 -> :8501)",
                "provision_fw": "🛡️ Create Cloud Firewall (22/80/443)",
                "provision_docr": "📦 Create Private Container Registry (DOCR)",
                "configure_dns": "🌍 Create DNS A / CNAME Record",
            }[k],
            key="do_ind_svc_sel",
        )
        i1, i2, i3 = st.columns(3)
        ind_target = i1.text_input("Name / Bucket / Endpoint ID / Domain", value="klingua-ai-assets", key="do_ind_target")
        ind_region = i2.selectbox("Region", options=list(DO_ALLOWED_REGIONS.keys()), key="do_ind_reg")
        ind_extra = i3.text_input("Target IP / Subdomain (for DNS)", value="", key="do_ind_extra")
        ind_dry = st.checkbox("🧪 Dry-Run Preview", value=True, key="do_ind_dry")
        if st.button("⚡ Execute DigitalOcean API Action", type="primary", key="do_ind_run_btn"):
            if svc_act == "provision_cdn":
                r = client.provision_cdn_endpoint(current_user=current_user, bucket_name=ind_target, region=ind_region, dry_run=ind_dry)
            elif svc_act == "purge_cdn":
                r = client.purge_cdn_cache(current_user=current_user, endpoint_id=ind_target, dry_run=ind_dry)
            elif svc_act == "provision_lb":
                r = client.provision_load_balancer(current_user=current_user, name=ind_target, region=ind_region, dry_run=ind_dry)
            elif svc_act == "provision_fw":
                r = client.provision_cloud_firewall(current_user=current_user, name=ind_target, dry_run=ind_dry)
            elif svc_act == "provision_docr":
                r = client.provision_container_registry(current_user=current_user, name=ind_target, dry_run=ind_dry)
            else:
                r = client.configure_dns_record(current_user=current_user, domain=ind_target, data=ind_extra, dry_run=ind_dry)
            if r.get("ok"):
                st.success("✅ Action succeeded!" + (" (Dry-Run)" if ind_dry else ""))
            else:
                st.error(f"❌ Action failed: {r.get('error')}")
            st.json(r)

    # ---- Tab 4: Generated Deployment Artifacts ----
    with tabs[3]:
        ci_yaml = build_klingua_cloud_init_yaml()
        k8s_yaml = build_klingua_k8s_manifests_yaml()
        df_txt = build_klingua_dockerfile()
        da1, da2, da3 = st.columns(3)
        da1.download_button("⬇️ Download cloud-init.yaml", data=ci_yaml.encode("utf-8"), file_name="klingua-cloud-init.yaml", mime="text/yaml", width="stretch", key="dl_do_cloudinit")
        da2.download_button("⬇️ Download k8s-deployment.yaml", data=k8s_yaml.encode("utf-8"), file_name="k8s-klingua-deployment.yaml", mime="text/yaml", width="stretch", key="dl_do_k8s")
        da3.download_button("⬇️ Download Dockerfile", data=df_txt.encode("utf-8"), file_name="Dockerfile", mime="text/plain", width="stretch", key="dl_do_dockerfile")
        with st.expander("👁️ Preview Kubernetes (DOKS) Manifest YAML", expanded=False):
            st.code(k8s_yaml, language="yaml")
