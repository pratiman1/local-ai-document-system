"""
tests/test_nyayaflow_sso_and_proxy.py
-------------------------------------
Pure-Python unit tests for Track B:
  - Node 1 vs Dedicated NyayaFlow Node 3 cookie/path/health isolation
  - HMAC-SHA256 SSO handoff token issue/verify/expiry/tamper/replay rejection
  - AuthDatabase.upsert_sso_user idempotency, verification, tenant/role sync, deactivation block
  - Relative `/nyayaflow/` studio_url and stdin-only SSO key sync with --server.baseUrlPath nyayaflow
"""

from __future__ import annotations

import base64
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.auth_db import AuthDatabase, AuthError
from services.nyayaflow_fleet_controller import (
    NyayaFlowFleetStateStore,
    probe_remote_nyayaflow_status,
    sync_code_to_nyayaflow_node3,
)
from services.reconnect_manager import (
    NYAYAFLOW_BASE_PATH,
    NYAYAFLOW_COOKIE_NAME,
    NYAYAFLOW_SSO_KEY_FILENAME,
    SESSION_COOKIE_NAME,
    _USED_SSO_JTIS,
    build_reconnect_watchdog_html,
    build_session_cookie_sync_html,
    extract_resumable_session_token,
    get_health_path,
    get_or_create_nyayaflow_sso_key,
    get_session_cookie_name,
    get_session_cookie_path,
    issue_nyayaflow_sso_token,
    verify_nyayaflow_sso_token,
)


def _decode_remote_python(cmd: list[str]) -> str:
    arg = cmd[-1]
    marker = "b64decode('"
    if marker not in arg:
        return ""
    b64 = arg.split(marker, 1)[1].split("')", 1)[0]
    return base64.b64decode(b64).decode("utf-8")


def test_cookie_and_health_path_isolation_by_node_role() -> None:
    prev = os.environ.get("LOCALAI_NODE_ROLE")
    try:
        os.environ["LOCALAI_NODE_ROLE"] = "controller_studio_hub"
        assert get_session_cookie_name() == SESSION_COOKIE_NAME == "localai_sid"
        assert get_session_cookie_path() == "/"
        assert get_health_path() == "/_stcore/health"
        assert "/_stcore/health" in build_reconnect_watchdog_html()
        set_n1 = build_session_cookie_sync_html(action="set", token="node1_tok_123456")
        assert "localai_sid=" in set_n1 and "Path=/;" in set_n1
        tok1, ck1 = extract_resumable_session_token({}, {"localai_sid": "node1_tok_123456", "nyayaflow_sid": "nf_tok_987654"})
        assert tok1 == "node1_tok_123456" and ck1 is True

        os.environ["LOCALAI_NODE_ROLE"] = "nyayaflow_dedicated"
        assert get_session_cookie_name() == NYAYAFLOW_COOKIE_NAME == "nyayaflow_sid"
        assert get_session_cookie_path() == NYAYAFLOW_BASE_PATH == "/nyayaflow"
        assert get_health_path() == "/nyayaflow/_stcore/health"
        assert "/nyayaflow/_stcore/health" in build_reconnect_watchdog_html()
        set_n3 = build_session_cookie_sync_html(action="set", token="nf_tok_987654321")
        assert "nyayaflow_sid=" in set_n3 and "Path=/nyayaflow;" in set_n3
        clr_n3 = build_session_cookie_sync_html(action="clear")
        assert "nyayaflow_sid=;" in clr_n3 and "Path=/nyayaflow;" in clr_n3
        tok3, ck3 = extract_resumable_session_token({}, {"localai_sid": "node1_tok_123456", "nyayaflow_sid": "nf_tok_987654"})
        assert tok3 == "nf_tok_987654" and ck3 is True
    finally:
        if prev is None:
            os.environ.pop("LOCALAI_NODE_ROLE", None)
        else:
            os.environ["LOCALAI_NODE_ROLE"] = prev


def test_sso_token_issue_verify_expiry_tamper_and_replay(tmp_path: Path) -> None:
    _USED_SSO_JTIS.clear()
    user = SimpleNamespace(
        username="advocate1",
        email="advocate1@example.com",
        full_name="Advocate One",
        role="admin",
        tenant_id="ten_0123456789abcdef",
    )

    # Missing key returns None and does not create key on verify
    assert verify_nyayaflow_sso_token("a.b", tmp_path) is None
    assert not (tmp_path / NYAYAFLOW_SSO_KEY_FILENAME).exists()

    # Issue creates key and produces valid token
    tok = issue_nyayaflow_sso_token(user, tmp_path, ttl_seconds=120)
    assert (tmp_path / NYAYAFLOW_SSO_KEY_FILENAME).is_file()
    assert len(get_or_create_nyayaflow_sso_key(tmp_path, allow_create=False)) >= 32

    # Valid round-trip
    claims = verify_nyayaflow_sso_token(tok, tmp_path)
    assert claims is not None
    assert claims["username"] == "advocate1"
    assert claims["email"] == "advocate1@example.com"
    assert claims["role"] == "admin"
    assert claims["tenant_id"] == "ten_0123456789abcdef"

    # Replay of same jti is rejected
    assert verify_nyayaflow_sso_token(tok, tmp_path) is None

    # Expired token rejected
    tok_exp = issue_nyayaflow_sso_token(user, tmp_path, ttl_seconds=60)
    assert verify_nyayaflow_sso_token(tok_exp, tmp_path, now=time.time() + 180) is None

    # Tampered signature rejected
    p_b64, s_b64 = tok_exp.split(".", 1)
    bad_sig = ("A" if s_b64[0] != "A" else "B") + s_b64[1:]
    assert verify_nyayaflow_sso_token(f"{p_b64}.{bad_sig}", tmp_path, check_replay=False) is None

    # Tampered payload rejected
    bad_pay = ("A" if p_b64[0] != "A" else "B") + p_b64[1:]
    assert verify_nyayaflow_sso_token(f"{bad_pay}.{s_b64}", tmp_path, check_replay=False) is None

    # Different key directory rejected
    other_dir = tmp_path / "other"
    other_dir.mkdir()
    get_or_create_nyayaflow_sso_key(other_dir, allow_create=True)
    assert verify_nyayaflow_sso_token(tok_exp, other_dir, check_replay=False) is None


def test_auth_db_upsert_sso_user_idempotent_and_deactivated_blocked(tmp_path: Path) -> None:
    db = AuthDatabase(db_path=tmp_path / "auth.db")

    u1 = db.upsert_sso_user(
        username="nyaya_admin",
        email="nyaya_admin@example.com",
        full_name="Nyaya Admin",
        role="admin",
        tenant_id="ten_abcdef0123456789",
    )
    assert u1.tenant_id == "ten_abcdef0123456789"
    assert u1.role == "admin"
    assert db.password_status(u1.user_id)["must_change"] is False

    # Second call updates tenant_id/role idempotently while preserving user_id
    u2 = db.upsert_sso_user(
        username="nyaya_admin",
        email="nyaya_admin@example.com",
        full_name="Nyaya Admin Updated",
        role="member",
        tenant_id="ten_1122334455667788",
    )
    assert u2.user_id == u1.user_id
    assert u2.tenant_id == "ten_1122334455667788"
    assert u2.role == "member"
    assert u2.full_name == "Nyaya Admin Updated"

    # Session creation & verification works
    sid = db.create_session(u2)
    assert db.verify_session(sid) is not None

    # Deactivated account is blocked
    with db._connect() as conn:
        conn.execute("UPDATE users SET is_active = 0 WHERE id = ?", (u1.user_id,))
    try:
        db.upsert_sso_user(
            username="nyaya_admin",
            email="nyaya_admin@example.com",
            full_name="Nyaya Admin",
            role="admin",
            tenant_id="ten_1122334455667788",
        )
        raise AssertionError("Expected AuthError for deactivated account")
    except AuthError:
        pass


def test_probe_remote_returns_proxied_studio_url_without_8501(tmp_path: Path) -> None:
    store = NyayaFlowFleetStateStore(db_path=tmp_path / "nyayaflow_fleet_state.db")
    store.update_state(
        droplet_id="634567907",
        private_ip="10.122.0.3",
        public_ip="192.0.2.10",
        power_status="active",
    )

    def fake_ssh(_cmd, **_kwargs):
        return SimpleNamespace(returncode=0, stdout='{"status":"ok"}', stderr="")

    st_info = probe_remote_nyayaflow_status(
        storage_root=tmp_path,
        known_hosts_path=str(tmp_path / "known_hosts"),
        ssh_runner=fake_ssh,
    )
    assert st_info["online"] is True
    assert st_info["studio_url"] == "/nyayaflow/"
    assert ":8501" not in st_info["studio_url"]


def test_sync_sends_sso_key_via_stdin_and_ensures_base_url_path(tmp_path: Path) -> None:
    store = NyayaFlowFleetStateStore(db_path=tmp_path / "nyayaflow_fleet_state.db")
    store.update_state(droplet_id="634567907", private_ip="10.122.0.3", power_status="active", deployed_sha="1111111")
    (tmp_path / "RELEASE_SHA").write_text("2222222\n", encoding="utf-8")

    captured: list[dict] = []

    def fake_deploy(**kwargs):
        return {"ok": True, "git_sha": kwargs["git_sha"]}

    def fake_ssh(cmd, **kwargs):
        captured.append({"cmd": cmd, "input": kwargs.get("input")})
        if "readlink" in cmd[-1]:
            return SimpleNamespace(returncode=0, stdout="releases/1111111\n", stderr="")
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps({"ok": True, "rolled_back": False, "streamlit_http": "200", "health_http": "200"}),
            stderr="",
        )

    with patch("services.nyayaflow_fleet_controller.record_runtime_incident"):
        res = sync_code_to_nyayaflow_node3(
            repo_root=tmp_path,
            storage_root=tmp_path,
            state_store=store,
            known_hosts_path=str(tmp_path / "known_hosts"),
            deploy_fn=fake_deploy,
            ssh_runner=fake_ssh,
        )

    assert res["ok"] is True
    restart_call = captured[1]
    stdin_payload = json.loads(restart_call["input"])
    assert stdin_payload.get("sso_key_b64")
    # Key must NEVER appear in command-line argv
    assert stdin_payload["sso_key_b64"] not in " ".join(restart_call["cmd"])

    remote_py = _decode_remote_python(restart_call["cmd"])
    assert "--server.baseUrlPath nyayaflow" in remote_py
    assert "/nyayaflow/_stcore/health" in remote_py
    assert NYAYAFLOW_SSO_KEY_FILENAME in remote_py
