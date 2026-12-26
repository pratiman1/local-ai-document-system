"""
services/admin_users_ui.py
--------------------------
The user-management part of the Admin Governance screen: roles and their modules,
account creation, and the user list.

Every permission and safety rule is enforced by `AuthDatabase`; the disabled buttons
here only save the admin a refused click. A change that takes access away, or gives
administrator access, is applied only after a second click on the exact action shown.
"""

from __future__ import annotations

import secrets
from typing import Any, Dict, List

import streamlit as st

from services.access_control import (
    ADMIN_ROLE,
    MODULE_KEYS,
    MODULE_LABELS,
    ValidationError,
    md_escape,
    validate_password_strength,
)
from services.auth_db import AuthDatabase, AuthError, AuthenticatedUser
from services.email_service import EmailConfigError, build_email_sender, is_smtp_configured
from services.thread_manager import sanitize_error_message

_PENDING = "_admin_users_pending"
_FLASH = "_admin_users_flash"
_FORM_NONCE = "_admin_users_form_nonce"


def _module_names(modules) -> str:
    return ", ".join(MODULE_LABELS[m] for m in modules) or "none"


def _flash(level: str, message: str) -> None:
    st.session_state[_FLASH] = (level, message)


def _ask(action: Dict[str, Any]) -> None:
    st.session_state[_PENDING] = action


def _forget_pending() -> None:
    st.session_state.pop(_PENDING, None)


def _apply(action: Dict[str, Any], actor: AuthenticatedUser, auth_db: AuthDatabase, bg_runner: Any) -> None:
    """Runs a confirmed action with the values the admin was shown (never "the opposite of now")."""
    kind, target = action["kind"], action["target"]
    try:
        if kind == "role":
            auth_db.set_user_role(actor, target, action["value"])
            done = f"`{action['name']}` now has the role `{action['value']}`."
        elif kind == "active":
            row = auth_db.set_user_active(actor, target, action["value"])
            done = f"`{action['name']}` is now {'active' if action['value'] else 'deactivated'}."
            if not action["value"] and bg_runner is not None:
                stopped = bg_runner.cancel_jobs_of_user(row["tenant_id"], target)
                if stopped:
                    done += f" Stopped {stopped} running or queued job(s); saved pages are kept."
        elif kind == "password":
            auth_db.reset_user_password(actor, target, action["value"])
            done = (
                f"Password of `{action['name']}` was reset and they were signed out. Give them the temporary "
                "password; they must choose a new one when they sign in."
            )
        elif kind == "delete_user":
            row = auth_db.delete_user(actor, target, action["value"])
            done = f"Deleted the user `{action['name']}`."
            if bg_runner is not None:
                stopped = bg_runner.cancel_jobs_of_user(row["tenant_id"], target)
                if stopped:
                    done += f" Stopped {stopped} running or queued job(s)."
        elif kind == "role_modules":
            auth_db.set_role_modules(actor, target, action["value"])
            done = f"Saved the modules of role `{target}`."
        elif kind == "delete_role":
            auth_db.delete_role(actor, target)
            done = f"Deleted role `{target}`."
        else:
            return
        _flash("success", done)
    except AuthError as err:
        _flash("error", sanitize_error_message(err))


def _confirmation(
    target_key: str, actor: AuthenticatedUser, auth_db: AuthDatabase, bg_runner: Any
) -> None:
    """Shows the Confirm / Cancel panel when the pending action belongs to this card."""
    action = st.session_state.get(_PENDING)
    if not action or action["card"] != target_key:
        return
    st.warning(action["question"])
    c1, c2, _ = st.columns([1.4, 1.4, 3])
    with c1:
        if st.button("Confirm", type="primary", key=f"gov_confirm_{target_key}"):
            _forget_pending()
            _apply(action, actor, auth_db, bg_runner)
            st.rerun()
    with c2:
        st.button("Cancel", key=f"gov_cancel_{target_key}", on_click=_forget_pending)


def _render_roles(
    actor: AuthenticatedUser, auth_db: AuthDatabase, roles: List[Dict[str, Any]], bg_runner: Any
) -> None:
    with st.expander("🧩 Roles & module access", expanded=False):
        st.caption(
            "A role decides which modules its users can open and run. Changes apply on the user's next action. "
            "A module switched off for the whole server stays off for every role."
        )
        for role in roles:
            name = role["name"]
            card = f"roledef_{name}"
            with st.container(border=True):
                st.markdown(f"**{name}** · {role['users']} user(s)")
                if name == ADMIN_ROLE:
                    st.caption("Every module, plus this admin screen. Cannot be changed.")
                    continue
                chosen = st.multiselect(
                    f"Modules for {name}",
                    options=list(MODULE_KEYS),
                    default=list(role["modules"]),
                    format_func=MODULE_LABELS.get,
                    key=f"gov_rolemods_{name}_{'-'.join(role['modules'])}",
                )
                b1, b2, _ = st.columns([1.2, 1.2, 3])
                with b1:
                    changed = set(chosen) != set(role["modules"])
                    if st.button("Save modules", key=f"gov_rolesave_{name}", disabled=not changed):
                        removed = [m for m in role["modules"] if m not in chosen]
                        action = {"kind": "role_modules", "target": name, "value": chosen, "card": card}
                        if not chosen:
                            _flash("error", "Choose at least one module for the role.")
                        elif removed and role["users"]:
                            action["question"] = (
                                f"{role['users']} user(s) with role `{name}` will lose: {_module_names(removed)}."
                            )
                            _ask(action)
                        else:
                            _apply(action, actor, auth_db, bg_runner)
                        st.rerun()
                with b2:
                    if not role["builtin"]:
                        st.button(
                            "Delete role",
                            key=f"gov_roledel_{name}",
                            disabled=bool(role["users"]),
                            help="Move its users to another role first." if role["users"] else None,
                            on_click=_ask,
                            args=(
                                {
                                    "kind": "delete_role",
                                    "target": name,
                                    "card": card,
                                    "question": f"Delete the role `{name}`?",
                                },
                            ),
                        )
                _confirmation(card, actor, auth_db, bg_runner)

        st.markdown("**Create a new role**")
        nonce = st.session_state.get(_FORM_NONCE, 0)
        with st.form(f"admin_create_role_form_{nonce}", clear_on_submit=False):
            role_name = st.text_input("Role name", placeholder="e.g. proofreader", max_chars=30)
            role_modules = st.multiselect(
                "Modules this role can use", options=list(MODULE_KEYS), format_func=MODULE_LABELS.get
            )
            submitted = st.form_submit_button("➕ Create Role")
        if submitted:
            try:
                created = auth_db.create_role(actor, role_name, role_modules)
                st.session_state[_FORM_NONCE] = nonce + 1
                _flash("success", f"Created role `{created}`.")
                st.rerun()
            except AuthError as err:
                st.error(sanitize_error_message(err))


def _render_create_user(actor: AuthenticatedUser, auth_db: AuthDatabase, roles: List[Dict[str, Any]]) -> None:
    by_name = {r["name"]: r for r in roles}
    with st.expander("➕ Create New User", expanded=False):
        nonce = st.session_state.get(_FORM_NONCE, 0)
        with st.form(f"admin_create_user_form_{nonce}", clear_on_submit=False):
            c1, c2 = st.columns(2)
            with c1:
                username = st.text_input("Username", placeholder="e.g. jane.doe", max_chars=40)
                full_name = st.text_input("Full Name", placeholder="e.g. Jane Doe", max_chars=120)
                names = list(by_name)
                role = st.selectbox(
                    "Role",
                    options=names,
                    index=names.index("member"),
                    format_func=lambda n: f"{n} — {_module_names(by_name[n]['modules'])}",
                )
            with c2:
                email = st.text_input("Email", placeholder="e.g. jane@company.com", max_chars=254)
                generate = st.checkbox("Auto-generate strong temporary password", value=False)
                password = st.text_input(
                    "Password (required unless auto-generating)",
                    type="password",
                    help="At least 8 characters with upper-case, lower-case and a digit.",
                )
                password_again = st.text_input("Confirm password", type="password")
            verified = st.checkbox("Pre-verify email (allow immediate sign-in without SMTP)", value=True)
            make_admin = st.checkbox("I confirm the new account gets full administrator access (role admin only)")
            submitted = st.form_submit_button("➕ Create User Account", type="primary")

        if not submitted:
            return
        if role == ADMIN_ROLE and not make_admin:
            st.error("Tick the administrator confirmation to create an admin account.")
            return
        if not generate and password != password_again:
            st.error("Passwords do not match.")
            return
        chosen = f"Aa1!{secrets.token_urlsafe(12)}" if generate else password
        try:
            created = auth_db.create_user_by_admin(
                actor,
                username=username,
                email=email,
                password=chosen,
                full_name=full_name,
                role=role,
                force_verified=bool(verified),
            )
        except AuthError as err:
            st.error(sanitize_error_message(err))
            return
        st.session_state[_FORM_NONCE] = nonce + 1
        message = f"Created `{created.username}` ({created.role}) in isolated tenant `{created.tenant_id}`."
        if generate:
            message += f" One-time generated password (copy now): `{chosen}`"
        if not verified:
            message += " They must verify their email (Verify Email → Resend code) before signing in."
        _flash("success", message)
        st.rerun()


def _render_user_card(
    actor: AuthenticatedUser,
    auth_db: AuthDatabase,
    user: Dict[str, Any],
    role_names: List[str],
    bg_runner: Any,
) -> None:
    uid, name, role = user["id"], user["username"], str(user["role"]).lower()
    card = f"user_{uid}"
    is_self = uid == actor.user_id
    pending_signup = not user["is_active"] and not user.get("deactivated_at")
    with st.container(border=True):
        info, role_col, status_col = st.columns([2.4, 1.4, 1.1])
        with info:
            st.markdown(
                f"**{md_escape(user['full_name'])}** ({md_escape(name)}) · {md_escape(user['email'])}"
                + (" · _you_" if is_self else "")
            )
            status = "🟢 Active" if user["is_active"] else ("⏳ Pending" if pending_signup else "🔴 Disabled")
            st.caption(
                f"Role: **`{role}`** · Provider: `{user.get('auth_provider') or 'local'}` · "
                f"{'✅ Verified' if user.get('email_verified') else '⏳ Unverified'} · {status}"
                f"{' · 🔒 Locked' if user.get('is_locked') else ''} · Tenant: `{user['tenant_id']}`"
            )
        with role_col:
            options = role_names if role in role_names else [*role_names, role]
            chosen = st.selectbox(
                f"Role of {name}",
                options=options,
                index=options.index(role),
                key=f"gov_rolesel_{uid}_{role}",
                disabled=is_self,
                label_visibility="collapsed",
            )
            if chosen == ADMIN_ROLE:
                question = f"Give `{name}` full administrator access, including every user account?"
            elif role == ADMIN_ROLE:
                question = f"Remove administrator access from `{name}`? They will be signed out."
            else:
                question = f"Change the role of `{name}` from `{role}` to `{chosen}`?"
            st.button(
                "Change role",
                key=f"gov_role_{uid}",
                disabled=is_self or chosen == role,
                on_click=_ask,
                args=({"kind": "role", "target": uid, "value": chosen, "name": name, "card": card, "question": question},),
            )
        with status_col:
            if not user["is_active"]:
                st.button(
                    "Activate",
                    key=f"gov_activate_{uid}",
                    on_click=_ask,
                    args=(
                        {
                            "kind": "active",
                            "target": uid,
                            "value": True,
                            "name": name,
                            "card": card,
                            "question": f"Activate `{name}`? They can sign in, and their email counts as verified.",
                        },
                    ),
                )
            if user["is_active"] or pending_signup:
                st.button(
                    "Deactivate",
                    key=f"gov_deactivate_{uid}",
                    disabled=is_self,
                    on_click=_ask,
                    args=(
                        {
                            "kind": "active",
                            "target": uid,
                            "value": False,
                            "name": name,
                            "card": card,
                            "question": (
                                f"Deactivate `{name}`? They are signed out and their running or queued jobs stop. "
                                "Their books and history are kept."
                            ),
                        },
                    ),
                )
            if user.get("is_locked") or int(user.get("failed_login_attempts") or 0) > 0:
                if st.button("🔓 Unlock", key=f"gov_unl_{uid}"):
                    try:
                        auth_db.unlock_user(actor, uid)
                        _flash("success", f"Unlocked `{name}`.")
                    except AuthError as err:
                        _flash("error", sanitize_error_message(err))
                    st.rerun()
            elif not user.get("email_verified") and not user.get("deactivated_at") and is_smtp_configured():
                if st.button("📧 Resend OTP", key=f"gov_otp_{uid}"):
                    try:
                        auth_db.resend_verification_code(
                            email=user["email"], email_sender=build_email_sender(), cooldown_seconds=0
                        )
                        st.success(f"Verification code resent to {md_escape(user['email'])}.")
                    except (AuthError, EmailConfigError) as err:
                        st.error(sanitize_error_message(err))
        if not is_self:
            _render_password_and_delete(user, card)
        _confirmation(card, actor, auth_db, bg_runner)


def _render_password_and_delete(user: Dict[str, Any], card: str) -> None:
    uid, name = user["id"], user["username"]
    with st.expander("🔑 Reset password / delete user", expanded=False):
        if (user.get("auth_provider") or "local") == "google":
            st.caption("Signs in with Google, so there is no password to reset.")
        else:
            temporary = st.text_input(
                f"Temporary password for {name}", type="password", key=f"gov_newpw_{uid}"
            )
            # Never disabled: the typed text only reaches the server when the box loses focus.
            if st.button("Reset password", key=f"gov_pwreset_{uid}"):
                try:
                    validate_password_strength(temporary, username=name, email=user["email"])
                except ValidationError as err:
                    st.error(str(err))
                    return
                _ask(
                    {
                        "kind": "password",
                        "target": uid,
                        "value": temporary,
                        "name": name,
                        "card": card,
                        "question": f"Reset the password of `{name}`? They are signed out everywhere.",
                    }
                )
        typed = st.text_input(f"Type {name} to delete this user", key=f"gov_delname_{uid}")
        if st.button("Delete user", key=f"gov_delete_{uid}"):
            if typed.strip().lower() != name.lower():
                st.error("Type the username exactly to confirm the deletion.")
                return
            _ask(
                {
                    "kind": "delete_user",
                    "target": uid,
                    "value": typed,
                    "name": name,
                    "card": card,
                    "question": (
                        f"Permanently delete `{name}`? This cannot be undone. Their running or queued jobs stop. "
                        "Books, job history and audit entries are kept."
                    ),
                }
            )


def render_user_management(*, current_user: AuthenticatedUser, auth_db: AuthDatabase, bg_runner: Any = None) -> None:
    with st.container(border=True):
        st.markdown("##### 👥 User Management (RBAC)")
        flash = st.session_state.pop(_FLASH, None)
        if flash:
            (st.success if flash[0] == "success" else st.error)(flash[1])
        try:
            roles = auth_db.list_roles(current_user)
            users = auth_db.list_all_users(current_user)
        except AuthError as err:
            st.error(sanitize_error_message(err))
            return
        _render_roles(current_user, auth_db, roles, bg_runner)
        _render_create_user(current_user, auth_db, roles)
        role_names = [r["name"] for r in roles]
        for user in users:
            _render_user_card(current_user, auth_db, user, role_names, bg_runner)
