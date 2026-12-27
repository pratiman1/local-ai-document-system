"""Admin button that switches NyayaFlow AI off: nothing happens until the admin confirms."""

from typing import Callable

import streamlit as st

_PENDING = "_nyayaflow_off_pending"


def _ask() -> None:
    st.session_state[_PENDING] = True


def forget_pending_switch_off() -> None:
    st.session_state.pop(_PENDING, None)


def render_switch_off(on_confirm: Callable[[], None]) -> None:
    """Shows the OFF button, or after a click the warning with Confirm / Cancel."""
    if not st.session_state.get(_PENDING):
        st.button("🔴 Switch NyayaFlow AI OFF", width="stretch", key="admin_nf_toggle_off", on_click=_ask)
        return
    st.warning(
        "Switch NyayaFlow AI OFF? If a DigitalOcean token is stored, the dedicated NyayaFlow server is "
        "powered off, snapshotted and then **deleted** (it is kept if the snapshot fails). Switching ON again "
        "rebuilds it from the snapshot, which takes several minutes."
    )
    if st.button("Confirm", type="primary", width="stretch", key="admin_nf_off_confirm"):
        forget_pending_switch_off()
        on_confirm()
    st.button("Cancel", width="stretch", key="admin_nf_off_cancel", on_click=forget_pending_switch_off)
