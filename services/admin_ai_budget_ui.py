"""
services/admin_ai_budget_ui.py
------------------------------
Admin-Only RBAC AI Cost Analytics (Daily & Monthly), Who-Used-What Ledger,
and Per-User Monthly Budget Controls for KLINGUA AI.

Strictly enforces `role == "admin"` on every render and mutation.
100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import csv
import io
from typing import Any, Dict, List, Optional

import streamlit as st

from services.ai_usage_ledger import (
    USD_TO_INR_APPROX,
    format_usd,
    get_ai_usage_ledger,
)


def _logs_to_csv(logs: List[Dict[str, Any]]) -> bytes:
    buf = io.StringIO()
    cols = [
        "created_at", "username", "user_role", "provider", "model",
        "action_label", "book_title", "input_tokens", "output_tokens",
        "total_tokens", "cost_usd", "consent_accepted", "latency_ms",
    ]
    writer = csv.DictWriter(buf, fieldnames=cols)
    writer.writeheader()
    for row in logs:
        writer.writerow({k: row.get(k, "") for k in cols})
    return buf.getvalue().encode("utf-8")


def render_admin_ai_cost_and_rbac_panel(
    *,
    current_user: Any,
    auth_db: Optional[Any] = None,
) -> None:
    """Renders the Admin-Only AI Cost Analytics & Per-User RBAC Monthly Budget Panel."""
    role = str(getattr(current_user, "role", "") or "").strip().lower()
    if role != "admin":
        st.error("403 Forbidden: Admin privileges required to view or manage AI costs and RBAC budgets.")
        return

    ledger = get_ai_usage_ledger()

    # Load all registered users from AuthDatabase so Admin can budget every user
    known_users: List[Dict[str, Any]] = []
    if auth_db is not None and hasattr(auth_db, "list_users"):
        try:
            for u in auth_db.list_users(current_user):
                if isinstance(u, dict):
                    known_users.append(u)
                else:
                    known_users.append({
                        "id": getattr(u, "id", 0),
                        "username": getattr(u, "username", ""),
                        "role": getattr(u, "role", "user"),
                    })
        except Exception:
            known_users = []

    summary = ledger.get_admin_cost_summary(known_users=known_users, recent_limit=150)
    pol = summary["global_policy"]

    # ---- 1. Daily & Monthly Executive Cost KPIs ----
    today_usd = summary["today_cost_usd"]
    month_usd = summary["month_cost_usd"]
    org_cap = float(pol["global_monthly_cap_usd"])
    cap_pct = round((month_usd / org_cap) * 100.0, 1) if org_cap > 0 else 0.0
    active_users_n = sum(1 for u in summary["per_user"] if u["month_calls"] > 0)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        f"Today's AI Cost ({summary['usage_date']})",
        format_usd(today_usd),
        f"≈ ₹{today_usd * USD_TO_INR_APPROX:.2f} · {summary['today_calls']} call(s)",
    )
    k2.metric(
        f"This Month's Cost ({summary['usage_month']})",
        format_usd(month_usd),
        f"≈ ₹{month_usd * USD_TO_INR_APPROX:.2f} · {summary['month_calls']} call(s)",
    )
    k3.metric(
        "Org Monthly Cap",
        format_usd(org_cap) if org_cap > 0 else "Unlimited",
        f"{cap_pct}% used" if org_cap > 0 else f"{summary['month_tokens']:,} tokens",
    )
    k4.metric(
        "Active AI Users (Month)",
        str(active_users_n),
        f"{summary['month_tokens']:,} total tokens",
    )

    # ---- 2. Global Admin Policy + Per-User RBAC Monthly Budget Manager ----
    gc1, gc2 = st.columns(2)
    with gc1:
        with st.container(border=True):
            st.markdown("##### 🛡️ Global AI Budget & Consent Policy (All Users)")
            g_cap = st.number_input(
                "Organization Monthly Cap (USD · 0 = Unlimited)",
                min_value=0.0,
                max_value=100000.0,
                value=float(pol["global_monthly_cap_usd"]),
                step=5.0,
                key="admin_ai_global_cap",
            )
            g_u_def = st.number_input(
                "Default User Monthly Budget (USD)",
                min_value=0.0,
                max_value=10000.0,
                value=float(pol["default_user_monthly_budget_usd"]),
                step=1.0,
                key="admin_ai_default_user_bud",
            )
            g_a_def = st.number_input(
                "Default Admin Monthly Budget (USD)",
                min_value=0.0,
                max_value=50000.0,
                value=float(pol["default_admin_monthly_budget_usd"]),
                step=5.0,
                key="admin_ai_default_admin_bud",
            )
            g_hard = st.checkbox(
                "Enforce Hard Budget Stop (strictly block paid DO AI once budget is reached)",
                value=bool(pol["enforce_hard_budget_stop"]),
                key="admin_ai_hard_stop",
            )
            g_consent = st.checkbox(
                "Require Explicit User Cost Consent Before Every DigitalOcean AI Session",
                value=bool(pol["require_user_cost_consent"]),
                key="admin_ai_req_consent",
            )
            if st.button("💾 Save Global AI Policy", type="primary", use_container_width=True, key="admin_ai_save_global"):
                ledger.set_global_policy(
                    current_user,
                    default_user_monthly_budget_usd=g_u_def,
                    default_admin_monthly_budget_usd=g_a_def,
                    global_monthly_cap_usd=g_cap,
                    enforce_hard_budget_stop=g_hard,
                    require_user_cost_consent=g_consent,
                )
                st.success("Global AI budget & consent policy saved and applied immediately to all users.")
                st.rerun()

    with gc2:
        with st.container(border=True):
            st.markdown("##### 👤 RBAC Per-User Monthly AI Budget Control")
            user_choices = [u["username"] for u in summary["per_user"]]
            if not user_choices:
                user_choices = [str(getattr(current_user, "username", "admin"))]
            sel_u = st.selectbox(
                "Select User to Configure Budget & Access",
                options=user_choices,
                key="admin_ai_rbac_user_sel",
            )
            u_row = next((u for u in summary["per_user"] if u["username"] == sel_u), None)
            u_role = u_row["role"] if u_row else "user"
            u_bud = ledger.get_user_budget(sel_u, role=u_role)
            u_uid = next((int(ku.get("id", 0)) for ku in known_users if ku.get("username") == sel_u), 0)

            st.caption(
                f"Role: **`{u_role}`** · Month Spend: **{format_usd(u_row['month_cost_usd'] if u_row else 0.0)}** · "
                f"Today: **{format_usd(u_row['today_cost_usd'] if u_row else 0.0)}**"
            )
            new_u_bud = st.number_input(
                f"Monthly Budget for `{sel_u}` (USD)",
                min_value=0.0,
                max_value=50000.0,
                value=float(u_bud["monthly_budget_usd"]),
                step=1.0,
                key=f"admin_ai_ubud_{sel_u}",
            )
            new_u_allow = st.checkbox(
                f"Allow `{sel_u}` to use Paid DigitalOcean AI",
                value=bool(u_bud["allow_paid_do_ai"]),
                key=f"admin_ai_uallow_{sel_u}",
            )
            new_u_cons = st.checkbox(
                f"Require `{sel_u}` to accept cost before running DO AI",
                value=bool(u_bud["require_cost_consent"]),
                key=f"admin_ai_ucons_{sel_u}",
            )
            if st.button(f"💾 Save RBAC Budget for `{sel_u}`", type="primary", use_container_width=True, key="admin_ai_save_user_bud"):
                ledger.set_user_budget(
                    current_user,
                    username=sel_u,
                    monthly_budget_usd=new_u_bud,
                    allow_paid_do_ai=new_u_allow,
                    require_cost_consent=new_u_cons,
                    user_id=u_uid,
                    role=u_role,
                )
                st.success(f"Updated monthly budget for `{sel_u}` to {format_usd(new_u_bud)} (Paid DO AI: {'ON' if new_u_allow else 'OFF'}).")
                st.rerun()

    # ---- 3. Who Used What — Per-User, Per-Model & Detailed Ledger ----
    t_users, t_models, t_logs = st.tabs([
        "👥 User-Wise Cost & Budgets",
        "🤖 Model-Wise Cost Breakdown",
        "📜 Detailed AI Usage Table",
    ])
    with t_users:
        if summary["per_user"]:
            st.dataframe(
                [
                    {
                        "User": r["username"],
                        "Role": r["role"],
                        "Today ($)": format_usd(r["today_cost_usd"]),
                        "Month ($)": format_usd(r["month_cost_usd"]),
                        "Month Calls": r["month_calls"],
                        "Month Tokens": f"{r['month_tokens']:,}",
                        "Monthly Budget ($)": format_usd(r["monthly_budget_usd"]),
                        "Remaining ($)": format_usd(r["remaining_usd"]),
                        "% Used": f"{r['pct_used']}%",
                        "DO AI Access": "🟢 Allowed" if r["allow_paid_do_ai"] else "🔴 Blocked",
                    }
                    for r in summary["per_user"]
                ],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No users recorded yet.")

    with t_models:
        if summary["per_model"]:
            st.dataframe(
                [
                    {
                        "Provider": r["provider"],
                        "Model": r["model"],
                        "Month Calls": r["calls"],
                        "Total Tokens": f"{r['total_tokens']:,}",
                        "Month Cost ($)": format_usd(r["cost_usd"]),
                        "Approx INR": f"₹{r['cost_usd'] * USD_TO_INR_APPROX:.2f}",
                    }
                    for r in summary["per_model"]
                ],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No AI model usage recorded this month yet.")

    with t_logs:
        logs = summary["recent_logs"]
        if logs:
            st.download_button(
                "⬇️ Export AI Usage Ledger (CSV)",
                data=_logs_to_csv(logs),
                file_name=f"klingua_ai_usage_{summary['usage_month']}.csv",
                mime="text/csv",
                key="admin_ai_usage_csv_dl",
            )
            st.dataframe(
                [
                    {
                        "Time (UTC)": r["created_at"][:19].replace("T", " "),
                        "User": r["username"],
                        "Role": r["user_role"],
                        "Provider": r["provider"],
                        "Model": r["model"],
                        "Action": r["action_label"],
                        "Book": r["book_title"] or "—",
                        "Tokens (In/Out)": f"{r['input_tokens']:,} / {r['output_tokens']:,}",
                        "Cost ($)": format_usd(r["cost_usd"]),
                        "Consent": "✅" if r["consent_accepted"] else "—",
                    }
                    for r in logs
                ],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("AI Usage table is empty. Usage is logged automatically on every AI call.")
