"""
services/admin_vault_ui.py
--------------------------
Streamlit Admin UI for the Encrypted Cloud & AI Access Keys Vault (Zero-SSH Runtime Config).

Renders 5 guided cards + Active Provider Priority Selector + Metadata-Only Vault Audit Log:
  1. DigitalOcean Serverless Inference (Primary AI Engine — auto `/v1/models` dropdowns)
  2. DigitalOcean Spaces (Cloud Document Storage — region dropdown + SigV4 Test Connection)
  3. Local Ubuntu Ollama Subsystem (Start / Stop / Restart + installed models + RAM readiness)
  4. DigitalOcean Personal Access Token (Optional Fallback Auth)
  5. Optional External AI / Translation Keys (Gemini, OpenAI, Bhashini)

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

from typing import Any, Dict, List

import streamlit as st

from services.admin_vault import (
    DEFAULT_PROVIDER_PRIORITY,
    DO_SPACES_REGIONS,
    assert_vault_admin,
)
from services.ollama_manager import (
    get_ollama_status,
    pull_ollama_model,
    restart_ollama,
    start_ollama,
    stop_ollama,
)
from services.runtime_secrets import get_runtime_secrets_service
from services.spaces_storage import derive_spaces_endpoint
from services.thread_manager import sanitize_error_message


_PROVIDER_LABELS: Dict[str, str] = {
    "do_inference": "1. DigitalOcean Serverless Inference (Recommended for VPS)",
    "ollama": "2. Local Ubuntu Ollama (Offline)",
    "gemini": "3. Google Gemini API",
    "openai": "4. OpenAI API",
    "bhashini": "5. Bhashini / Custom Translation API",
    "human_only": "6. Human-Only Fallback (Flag for Human Review)",
}


def _status_badge(rec: Dict[str, Any]) -> str:
    st_code = str(rec.get("last_test_status") or "not_configured").lower()
    lat = rec.get("last_latency_ms")
    lat_str = f" · {lat} ms" if lat is not None else ""
    if not rec.get("is_configured"):
        return "⚪ Not Configured"
    if not rec.get("is_enabled"):
        return "⏸️ Configured (Disabled)"
    if st_code == "connected":
        return f"🟢 Connected{lat_str}"
    if st_code == "balance_exhausted":
        return "💳 Balance Exhausted (402)"
    if st_code == "rate_limited":
        return "⏳ Quota / Rate Limited (429)"
    if st_code == "invalid":
        return "🔴 Invalid Key"
    if st_code == "offline":
        return "🟠 Offline / Unreachable"
    return "🔵 Saved (Not Tested Yet)"


def render_admin_access_keys_vault(current_user: Any) -> None:
    """Renders the Admin-Only Cloud & AI Access Keys Vault console."""
    try:
        assert_vault_admin(current_user)
    except PermissionError as err:
        st.error(sanitize_error_message(err))
        return

    rts = get_runtime_secrets_service()
    masked = rts.list_masked(current_user)
    ai_sum = rts.get_active_ai_subsystem_summary()

    st.markdown("### 🔑 Cloud & AI Access Keys Vault (Zero-SSH Runtime Config)")
    st.caption(
        f"Encrypted at rest (`{rts.vault.encryption_backend}`) · "
        f"Active AI Engine: **{ai_sum['status_label']}** · "
        "All changes take effect immediately across AI Polish, Translator, NyayaFlow & Background Workers with **zero server restart**."
    )

    notice = st.session_state.pop("admin_vault_notice", None)
    if notice:
        lvl, msg = notice
        getattr(st, lvl if lvl in ("success", "warning", "error", "info") else "info")(msg)

    # ---- Top Provider Priority Selector ----
    with st.container(border=True):
        st.markdown("##### 🔀 Active AI Provider Priority Order (Failover Chain)")
        cur_prio = rts.get_provider_priority()
        pc1, pc2 = st.columns([3.0, 1.2])
        with pc1:
            selected_prio = st.multiselect(
                "Order of AI providers to try (top to bottom; always falls back safely to Human Review)",
                options=list(DEFAULT_PROVIDER_PRIORITY),
                default=[p for p in cur_prio if p in DEFAULT_PROVIDER_PRIORITY],
                format_func=lambda k: _PROVIDER_LABELS.get(k, k),
                key="vault_provider_priority_ms",
            )
        with pc2:
            st.write("")
            if st.button("💾 Save Priority Order", type="primary", width="stretch", key="vault_save_prio_btn"):
                rts.set_provider_priority(current_user, selected_prio or list(DEFAULT_PROVIDER_PRIORITY))
                st.session_state["admin_vault_notice"] = ("success", "Updated AI Provider Priority Order immediately (zero restart).")
                st.rerun()

    # =========================================================================
    # CARD 1: DigitalOcean Serverless Inference (Primary AI Engine)
    # =========================================================================
    do_key_rec = masked["do_model_access_key"]
    do_url_rec = masked["do_base_url"]
    do_pol_rec = masked["do_polish_model"]
    do_leg_rec = masked["do_legal_model"]
    do_models: List[str] = list((do_key_rec.get("metadata") or {}).get("available_models") or [])
    if not do_models:
        do_models = ["qwen3.8-max", "anthropic-claude-4.6-sonnet", "openai-gpt-4.1", "deepseek-v4-pro-0813", "llama3.3-70b-instruct"]
    # Always float Gate-0 validated frontier literary models to the top
    for _prio_m in ("anthropic-claude-4.6-sonnet", "qwen3.8-max"):
        if _prio_m in do_models:
            do_models.remove(_prio_m)
            do_models.insert(0, _prio_m)

    with st.container(border=True):
        h1, h2 = st.columns([3.2, 1.4])
        with h1:
            st.markdown(f"##### 🌊 Card 1 — DigitalOcean Serverless Inference (Primary AI Engine) · {_status_badge(do_key_rec)}")
            st.caption("Copy your Model Access Key from DigitalOcean Control Panel → GenAI Platform → Serverless Inference → Create Model Access Key.")
        with h2:
            def _on_toggle_do() -> None:
                val = bool(st.session_state.get("vault_do_inf_enabled"))
                rts.set_enabled(current_user, key_name="do_model_access_key", enabled=val)
                st.session_state["admin_vault_notice"] = (
                    "info",
                    f"DigitalOcean Serverless Inference switched {'ON' if val else 'OFF'}.",
                )

            st.session_state["vault_do_inf_enabled"] = bool(do_key_rec.get("is_enabled"))
            st.toggle(
                "Active ON/OFF",
                key="vault_do_inf_enabled",
                on_change=_on_toggle_do,
            )

        c1, c2 = st.columns(2)
        with c1:
            show_do_k = st.checkbox("Show key while pasting", value=False, key="vault_show_do_k")
            do_key_in = st.text_input(
                f"Model Access Key (Saved: `{do_key_rec['masked_preview'] or 'None'}`)",
                value="",
                type="default" if show_do_k else "password",
                placeholder="Paste new DigitalOcean Model Access Key...",
                key="vault_do_key_input",
            )
        with c2:
            do_url_in = st.text_input(
                "Base URL",
                value=do_url_rec["masked_preview"] or "https://inference.do-ai.run/v1",
                key="vault_do_url_input",
            )

        m1, m2 = st.columns(2)
        cur_pol_val = do_pol_rec["masked_preview"] or do_models[0]
        if cur_pol_val and cur_pol_val not in do_models:
            do_models = [cur_pol_val] + do_models
        cur_leg_val = do_leg_rec["masked_preview"] or do_models[0]
        if cur_leg_val and cur_leg_val not in do_models:
            do_models = [cur_leg_val] + do_models
        with m1:
            do_pol_sel = st.selectbox(
                "Default Polishing Model (auto-populated via `/v1/models`)",
                options=do_models,
                index=do_models.index(cur_pol_val),
                key="vault_do_pol_model",
            )
        with m2:
            do_leg_sel = st.selectbox(
                "Default Legal / NyayaFlow Model",
                options=do_models,
                index=do_models.index(cur_leg_val),
                key="vault_do_leg_model",
            )

        b1, b2, b3 = st.columns(3)
        with b1:
            if st.button("💾 Save DO Inference", type="primary", width="stretch", key="vault_save_do_btn"):
                if do_key_in.strip():
                    rts.save_credential(current_user, key_name="do_model_access_key", value=do_key_in.strip(), is_enabled=True)
                elif do_key_rec.get("is_configured") and not do_key_rec.get("is_enabled"):
                    rts.set_enabled(current_user, key_name="do_model_access_key", enabled=True)
                rts.save_credential(current_user, key_name="do_base_url", value=do_url_in.strip() or "https://inference.do-ai.run/v1", is_enabled=True)
                rts.save_credential(current_user, key_name="do_polish_model", value=do_pol_sel, is_enabled=True)
                rts.save_credential(current_user, key_name="do_legal_model", value=do_leg_sel, is_enabled=True)
                st.session_state["admin_vault_notice"] = ("success", "Saved & enabled DigitalOcean Serverless Inference settings (encrypted at rest).")
                st.rerun()
        with b2:
            if st.button("🧪 Test Connection & Fetch Models", width="stretch", key="vault_test_do_btn"):
                # Auto-save any newly pasted key/URL before testing so 1-click Paste -> Test works seamlessly
                if do_key_in.strip():
                    rts.save_credential(current_user, key_name="do_model_access_key", value=do_key_in.strip(), is_enabled=True)
                if do_url_in.strip():
                    rts.save_credential(current_user, key_name="do_base_url", value=do_url_in.strip(), is_enabled=True)
                with st.spinner("Testing DigitalOcean Serverless Inference `/v1/models`..."):
                    tres = rts.test_do_inference_connection(current_user)
                st.session_state["admin_vault_notice"] = (
                    "success" if tres["ok"] else "error",
                    tres["message"],
                )
                st.rerun()
        with b3:
            if st.button("🗑️ Clear Key", width="stretch", key="vault_clear_do_btn"):
                rts.clear_credential(current_user, key_name="do_model_access_key")
                st.session_state["admin_vault_notice"] = ("warning", "Cleared DigitalOcean Model Access Key. AI subsystem updated immediately.")
                st.rerun()
        if do_key_rec.get("last_error_msg"):
            st.caption(f"⚠️ Last error: `{do_key_rec['last_error_msg']}`")

    # =========================================================================
    # CARD 2: DigitalOcean Spaces (Cloud Document Storage)
    # =========================================================================
    sp_ak = masked["do_spaces_access_key"]
    sp_sk = masked["do_spaces_secret_key"]
    sp_bk = masked["do_spaces_bucket"]
    sp_rg = masked["do_spaces_region"]

    with st.container(border=True):
        s1, s2 = st.columns([3.2, 1.4])
        with s1:
            st.markdown(f"##### ☁️ Card 2 — DigitalOcean Spaces (Cloud Storage) · {_status_badge(sp_ak)}")
            st.caption("Copy Spaces Access Key & Secret from DigitalOcean → API → Spaces Keys.")
        with s2:
            def _on_toggle_sp() -> None:
                val = bool(st.session_state.get("vault_sp_enabled"))
                rts.set_enabled(current_user, key_name="do_spaces_access_key", enabled=val)
                rts.set_enabled(current_user, key_name="do_spaces_secret_key", enabled=val)
                st.session_state["admin_vault_notice"] = ("info", f"DigitalOcean Spaces switched {'ON' if val else 'OFF'}.")

            st.session_state["vault_sp_enabled"] = bool(sp_ak.get("is_enabled"))
            st.toggle("Active ON/OFF", key="vault_sp_enabled", on_change=_on_toggle_sp)

        sc1, sc2 = st.columns(2)
        with sc1:
            sp_ak_in = st.text_input(
                f"Spaces Access Key (Saved: `{sp_ak['masked_preview'] or 'None'}`)",
                value="",
                type="password",
                key="vault_sp_ak_in",
            )
            sp_bk_in = st.text_input(
                "Bucket Name",
                value=sp_bk["masked_preview"] or "",
                key="vault_sp_bk_in",
            )
        with sc2:
            sp_sk_in = st.text_input(
                f"Spaces Secret Key (Saved: `{sp_sk['masked_preview'] or 'None'}`)",
                value="",
                type="password",
                key="vault_sp_sk_in",
            )
            cur_reg = sp_rg["masked_preview"] if sp_rg["masked_preview"] in DO_SPACES_REGIONS else "blr1"
            sp_rg_in = st.selectbox(
                "Region",
                options=list(DO_SPACES_REGIONS),
                index=DO_SPACES_REGIONS.index(cur_reg),
                key="vault_sp_rg_in",
            )
        st.caption(f"Auto-derived S3 Endpoint: `{derive_spaces_endpoint(sp_rg_in)}`")

        sb1, sb2, sb3 = st.columns(3)
        with sb1:
            if st.button("💾 Save Spaces Config", type="primary", width="stretch", key="vault_save_sp_btn"):
                if sp_ak_in.strip():
                    rts.save_credential(current_user, key_name="do_spaces_access_key", value=sp_ak_in.strip(), is_enabled=True)
                if sp_sk_in.strip():
                    rts.save_credential(current_user, key_name="do_spaces_secret_key", value=sp_sk_in.strip(), is_enabled=True)
                rts.save_credential(current_user, key_name="do_spaces_bucket", value=sp_bk_in.strip(), is_enabled=True)
                rts.save_credential(current_user, key_name="do_spaces_region", value=sp_rg_in, is_enabled=True)
                st.session_state["admin_vault_notice"] = ("success", "Saved & enabled DigitalOcean Spaces credentials.")
                st.rerun()
        with sb2:
            if st.button("🧪 Test Bucket Connection", width="stretch", key="vault_test_sp_btn"):
                if sp_ak_in.strip():
                    rts.save_credential(current_user, key_name="do_spaces_access_key", value=sp_ak_in.strip(), is_enabled=True)
                if sp_sk_in.strip():
                    rts.save_credential(current_user, key_name="do_spaces_secret_key", value=sp_sk_in.strip(), is_enabled=True)
                if sp_bk_in.strip():
                    rts.save_credential(current_user, key_name="do_spaces_bucket", value=sp_bk_in.strip(), is_enabled=True)
                rts.save_credential(current_user, key_name="do_spaces_region", value=sp_rg_in, is_enabled=True)
                with st.spinner("Testing Spaces bucket access via AWS SigV4..."):
                    sres = rts.test_spaces_connection(current_user)
                st.session_state["admin_vault_notice"] = ("success" if sres["ok"] else "error", sres["message"])
                st.rerun()
        with sb3:
            if st.button("🗑️ Clear Spaces Keys", width="stretch", key="vault_clear_sp_btn"):
                rts.clear_credential(current_user, key_name="do_spaces_access_key")
                rts.clear_credential(current_user, key_name="do_spaces_secret_key")
                st.session_state["admin_vault_notice"] = ("warning", "Cleared DigitalOcean Spaces keys. Storage reverted to local disk.")
                st.rerun()

    # =========================================================================
    # CARD 3: Local Ubuntu Ollama Subsystem (Start / Stop / Restart)
    # =========================================================================
    ol_host_rec = masked["ollama_host_url"]
    ol_mod_rec = masked["ollama_default_model"]
    cur_ol_host = ol_host_rec["masked_preview"] or "http://127.0.0.1:11434"
    ol_status = get_ollama_status(cur_ol_host, timeout=1.0)

    with st.container(border=True):
        o1, o2 = st.columns([3.2, 1.4])
        with o1:
            ol_badge = "🟢 Running" if ol_status["running"] else ("🔴 Stopped" if ol_status["binary_installed"] else "⚠️ Not Installed")
            ram_str = (
                f" · Free RAM: `{ol_status['ram_available_gb']} / {ol_status['ram_total_gb']} GB`"
                if ol_status.get("ram_total_gb") is not None
                else ""
            )
            gpu_str = (
                f" · GPU: `{ol_status['gpu_name']}` (`{ol_status['gpu_vram_free_gb']}/{ol_status['gpu_vram_total_gb']} GB VRAM`)"
                if ol_status.get("gpu_available")
                else " · GPU: `CPU-Only`"
            )
            st.markdown(f"##### 🤖 Card 3 — Local Ubuntu Ollama Subsystem · {ol_badge}{ram_str}{gpu_str}")
            st.caption("Keep OFF on 4 GB CPU VPS when using DigitalOcean Serverless Inference; start only for 100% offline local polishing.")
        with o2:
            def _on_toggle_ol() -> None:
                val = bool(st.session_state.get("vault_ol_enabled"))
                rts.set_enabled(current_user, key_name="ollama_host_url", enabled=val)
                st.session_state["admin_vault_notice"] = ("info", f"Local Ollama integration switched {'ON' if val else 'OFF'}.")

            st.session_state["vault_ol_enabled"] = bool(ol_host_rec.get("is_enabled", True))
            st.toggle("Active ON/OFF", key="vault_ol_enabled", on_change=_on_toggle_ol)

        oc1, oc2 = st.columns(2)
        with oc1:
            ol_host_in = st.text_input("Ollama Host URL (Loopback Only)", value=cur_ol_host, key="vault_ol_host_in")
        with oc2:
            ol_models = ol_status.get("models") or ["qwen2.5:1.5b-instruct", "qwen2.5:3b-instruct", "qwen2.5:0.5b"]
            cur_ol_m = ol_mod_rec["masked_preview"] or ol_status.get("recommended_model") or ol_models[0]
            if cur_ol_m not in ol_models:
                ol_models = [cur_ol_m] + ol_models
            ol_mod_sel = st.selectbox("Default Local Polishing Model", options=ol_models, index=ol_models.index(cur_ol_m), key="vault_ol_mod_sel")

        ob1, ob2, ob3, ob4, ob5 = st.columns(5)
        with ob1:
            if st.button("▶️ Start Ollama", width="stretch", key="vault_ol_start"):
                res_o = start_ollama(current_user, host_url=ol_host_in)
                st.session_state["admin_vault_notice"] = ("success" if res_o["ok"] else "warning", res_o["message"])
                st.rerun()
        with ob2:
            if st.button("⏹️ Stop Ollama", width="stretch", key="vault_ol_stop"):
                res_o = stop_ollama(current_user, host_url=ol_host_in)
                st.session_state["admin_vault_notice"] = ("success" if res_o["ok"] else "warning", res_o["message"])
                st.rerun()
        with ob3:
            if st.button("🔄 Restart Ollama", width="stretch", key="vault_ol_restart"):
                res_o = restart_ollama(current_user, host_url=ol_host_in)
                st.session_state["admin_vault_notice"] = ("success" if res_o["ok"] else "warning", res_o["message"])
                st.rerun()
        with ob4:
            if st.button(f"⬇️ Pull `{ol_mod_sel}`", width="stretch", key="vault_ol_pull"):
                with st.spinner(f"Pulling `{ol_mod_sel}` into Local Ollama..."):
                    p_res = pull_ollama_model(current_user, ol_mod_sel, host_url=ol_host_in)
                st.session_state["admin_vault_notice"] = ("success" if p_res["ok"] else "error", p_res["message"])
                st.rerun()
        with ob5:
            if st.button("💾 Save Ollama", type="primary", width="stretch", key="vault_ol_save"):
                rts.save_credential(current_user, key_name="ollama_host_url", value=ol_host_in.strip(), is_enabled=True)
                rts.save_credential(current_user, key_name="ollama_default_model", value=ol_mod_sel, is_enabled=True)
                st.session_state["admin_vault_notice"] = ("success", "Saved Local Ollama settings.")
                st.rerun()

    # =========================================================================
    # CARD 4: DigitalOcean Personal Access Token (Optional Fallback)
    # =========================================================================
    pat_rec = masked["do_personal_access_token"]
    with st.container(border=True):
        p1, p2 = st.columns([3.2, 1.4])
        with p1:
            st.markdown(f"##### 🪪 Card 4 — DigitalOcean Personal Access Token (Optional Fallback) · {_status_badge(pat_rec)}")
            st.caption("Used automatically as fallback auth for Serverless Inference when no scoped Model Access Key is entered.")
        with p2:
            def _on_toggle_pat() -> None:
                val = bool(st.session_state.get("vault_pat_enabled"))
                rts.set_enabled(current_user, key_name="do_personal_access_token", enabled=val)
                st.session_state["admin_vault_notice"] = ("info", f"DigitalOcean PAT switched {'ON' if val else 'OFF'}.")

            st.session_state["vault_pat_enabled"] = bool(pat_rec.get("is_enabled"))
            st.toggle("Active ON/OFF", key="vault_pat_enabled", on_change=_on_toggle_pat)
        with st.form("vault_pat_form", clear_on_submit=True, border=False):
            pat_in = st.text_input(
                f"Personal Access Token (Saved: `{pat_rec['masked_preview'] or 'None'}`)",
                value="",
                type="password",
                key="vault_pat_in",
            )
            pb1, pb2 = st.columns(2)
            with pb1:
                save_pat_clicked = st.form_submit_button("💾 Save DO PAT", type="primary", width="stretch")
            with pb2:
                clear_pat_clicked = st.form_submit_button("🗑️ Clear DO PAT", width="stretch")
        if save_pat_clicked:
            if pat_in.strip():
                rts.save_credential(current_user, key_name="do_personal_access_token", value=pat_in.strip(), is_enabled=True)
                st.session_state["admin_vault_notice"] = ("success", "Saved DigitalOcean Personal Access Token.")
                st.rerun()
            else:
                st.session_state["admin_vault_notice"] = ("warning", "Paste a DigitalOcean Personal Access Token (`dop_v1_...`) before clicking Save.")
                st.rerun()
        if clear_pat_clicked:
            rts.clear_credential(current_user, key_name="do_personal_access_token")
            st.session_state["admin_vault_notice"] = ("warning", "Cleared DigitalOcean Personal Access Token.")
            st.rerun()

    # =========================================================================
    # CARD 5: Optional External AI / Translation Keys (Gemini, OpenAI, Bhashini)
    # =========================================================================
    gem_rec = masked["gemini_api_key"]
    oai_rec = masked["openai_api_key"]
    bha_rec = masked["bhashini_api_key"]
    bha_url = masked["bhashini_endpoint_url"]
    hf_rec = masked["huggingface_token"]

    with st.container(border=True):
        st.markdown("##### 🌐 Card 5 — External AI, Translation & Hugging Face Model Hub Keys")
        st.caption("Paste your Hugging Face Token (`hf_...`) here to download gated IndicTrans2 models with zero SSH.")
        e1, e2 = st.columns(2)
        with e1:
            gem_in = st.text_input(f"Gemini API Key (Saved: `{gem_rec['masked_preview'] or 'None'}`)", value="", type="password", key="vault_gem_in")
            oai_in = st.text_input(f"OpenAI API Key (Saved: `{oai_rec['masked_preview'] or 'None'}`)", value="", type="password", key="vault_oai_in")
            hf_in = st.text_input(
                f"Hugging Face Access Token / HF_TOKEN (Saved: `{hf_rec['masked_preview'] or 'None'}`)",
                value="",
                type="password",
                placeholder="hf_...",
                help="Copy from huggingface.co/settings/tokens and accept the license on ai4bharat/indictrans2-en-indic-1B.",
                key="vault_hf_in",
            )
        with e2:
            bha_in = st.text_input(f"Bhashini / Custom API Key (Saved: `{bha_rec['masked_preview'] or 'None'}`)", value="", type="password", key="vault_bha_in")
            bha_u_in = st.text_input("Bhashini / Custom Endpoint URL", value=bha_url["masked_preview"] or "", key="vault_bha_url_in")

        eb1, eb2 = st.columns(2)
        with eb1:
            if st.button("💾 Save External & HF Keys", type="primary", width="stretch", key="vault_save_ext_btn"):
                if gem_in.strip():
                    rts.save_credential(current_user, key_name="gemini_api_key", value=gem_in.strip(), is_enabled=True)
                if oai_in.strip():
                    rts.save_credential(current_user, key_name="openai_api_key", value=oai_in.strip(), is_enabled=True)
                if hf_in.strip():
                    rts.save_credential(current_user, key_name="huggingface_token", value=hf_in.strip(), is_enabled=True)
                if bha_in.strip():
                    rts.save_credential(current_user, key_name="bhashini_api_key", value=bha_in.strip(), is_enabled=True)
                if bha_u_in.strip():
                    rts.save_credential(current_user, key_name="bhashini_endpoint_url", value=bha_u_in.strip(), is_enabled=True)
                st.session_state["admin_vault_notice"] = ("success", "Saved external AI & Hugging Face keys (encrypted at rest).")
                st.rerun()
        with eb2:
            if st.button("🗑️ Clear All External & HF Keys", width="stretch", key="vault_clear_ext_btn"):
                for k_ext in ("gemini_api_key", "openai_api_key", "bhashini_api_key", "huggingface_token"):
                    rts.clear_credential(current_user, key_name=k_ext)
                st.session_state["admin_vault_notice"] = ("warning", "Cleared all external AI & Hugging Face keys.")
                st.rerun()

    # ---- Metadata-Only Vault Audit Trail ----
    with st.expander("📋 Vault Audit Trail (Metadata Only — Zero Secrets Logged)", expanded=False):
        audit_rows = rts.list_audit(current_user, limit=30)
        if audit_rows:
            st.dataframe(audit_rows, width="stretch", hide_index=True)
        else:
            st.caption("No vault changes recorded yet.")
