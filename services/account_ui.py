"""
services/account_ui.py
----------------------
The signed-in user's own account: changing the password, including the change that is
forced after an administrator has reset it. `AuthDatabase` enforces every rule.
"""

from __future__ import annotations

import streamlit as st

from services.auth_db import AuthDatabase, AuthError
from services.thread_manager import sanitize_error_message

_NONCE = "_account_password_nonce"
_DONE = "_account_password_done"


def render_change_password_form(*, auth_db: AuthDatabase, session_token: str) -> None:
    if st.session_state.pop(_DONE, False):
        st.success("Password changed. Your other sessions were signed out.")
    nonce = st.session_state.get(_NONCE, 0)
    with st.form(f"change_password_form_{nonce}"):
        current = st.text_input("Current password", type="password")
        new = st.text_input("New password", type="password")
        again = st.text_input("Repeat new password", type="password")
        submitted = st.form_submit_button("Change password")
    if not submitted:
        return
    if new != again:
        st.error("The new passwords do not match.")
        return
    try:
        auth_db.change_own_password(session_token, current, new)
    except AuthError as err:
        st.error(sanitize_error_message(err))
        return
    st.session_state[_NONCE] = nonce + 1
    st.session_state[_DONE] = True
    st.rerun()


def render_forced_password_change(*, auth_db: AuthDatabase, session_token: str) -> None:
    st.subheader("Choose a new password")
    st.info("An administrator set a temporary password. Enter it below, then choose your own to continue.")
    render_change_password_form(auth_db=auth_db, session_token=session_token)
    if st.button("Sign Out", key="forced_password_sign_out"):
        auth_db.revoke_session(session_token)
        st.session_state.pop("auth_session_token", None)
        st.session_state["_clear_session_cookie_once"] = True
        st.rerun()
