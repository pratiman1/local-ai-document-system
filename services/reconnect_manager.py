"""
services/reconnect_manager.py
-----------------------------
Automatic Server-Restart Reconnect Watchdog & Seamless Post-Restart Session Recovery.

When the Streamlit server stops, crashes, or restarts:
  1. The browser-side watchdog (injected once into `window.parent`) polls `/_stcore/health`
     every 4 seconds with an AbortController timeout.
  2. When the server goes down (2 consecutive failed checks), it displays a clean floating
     top banner (`🔄 Server restarting — reconnecting automatically...`) instead of leaving
     the user stuck on a dead WebSocket modal.
  3. As soon as `/_stcore/health` returns HTTP 200 OK again, it automatically reloads
     `window.parent` so the browser reconnects cleanly.
  4. On reload, the `SameSite=Strict` session cookie (`localai_sid`) restores the existing
     SQLite-verified `AuthDB` session seamlessly (and is cleared immediately on Sign Out or
     if expired/revoked).

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import threading
import time
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

from services.admin_vault import write_secret_file_exclusive

SESSION_COOKIE_NAME = "localai_sid"
NYAYAFLOW_COOKIE_NAME = "nyayaflow_sid"
NYAYAFLOW_BASE_PATH = "/nyayaflow"
NYAYAFLOW_SSO_KEY_FILENAME = ".nyayaflow_sso.key"
DEFAULT_POLL_INTERVAL_MS = 10000
DEFAULT_FETCH_TIMEOUT_MS = 8000
DEFAULT_OFFLINE_THRESHOLD = 4
DEFAULT_RELOAD_COOLDOWN_MS = 60000
DEFAULT_COOKIE_MAX_AGE_SEC = 86400  # 24 hours (actual expiry still enforced by SQLite AuthDB)

_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9._\-~+=]{8,512}$")
_SSO_REPLAY_LOCK = threading.Lock()
_USED_SSO_JTIS: Dict[str, float] = {}


def is_nyayaflow_dedicated_node() -> bool:
    """Returns True when running inside the dedicated NyayaFlow AI Node 3 process."""
    return os.environ.get("LOCALAI_NODE_ROLE", "").strip() == "nyayaflow_dedicated"


def get_session_cookie_name() -> str:
    """Isolates Node 3 cookie name from Node 1 so same-origin `/nyayaflow/` never clobbers `/`."""
    return NYAYAFLOW_COOKIE_NAME if is_nyayaflow_dedicated_node() else SESSION_COOKIE_NAME


def get_session_cookie_path() -> str:
    """Scopes Node 3 cookie strictly to `/nyayaflow` so it stays isolated from Node 1 (`/`)."""
    return NYAYAFLOW_BASE_PATH if is_nyayaflow_dedicated_node() else "/"


def get_health_path() -> str:
    """Returns the Streamlit health probe URL matching `--server.baseUrlPath`."""
    return f"{NYAYAFLOW_BASE_PATH}/_stcore/health" if is_nyayaflow_dedicated_node() else "/_stcore/health"


def _b64u_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64u_decode(text: str) -> bytes:
    pad = "=" * ((4 - (len(text) % 4)) % 4)
    return base64.urlsafe_b64decode((text + pad).encode("ascii"))


def _decode_sso_key_bytes(raw: bytes) -> bytes:
    stripped = (raw or b"").strip()
    if not stripped:
        return b""
    decoded = b""
    try:
        decoded = _b64u_decode(stripped.decode("ascii"))
    except (ValueError, UnicodeDecodeError):
        decoded = b""
    if len(decoded) >= 32:
        return decoded
    return stripped if len(stripped) >= 32 else b""


def get_or_create_nyayaflow_sso_key(storage_root: Path, *, allow_create: bool = True) -> bytes:
    """
    Loads the shared 32-byte HMAC-SHA256 key (`storage/.nyayaflow_sso.key`, mode 0600) used
    to sign short-lived Node 1 -> Node 3 SSO handoff tokens.
    """
    root = Path(storage_root)
    target = root / NYAYAFLOW_SSO_KEY_FILENAME
    if not target.is_file():
        if not allow_create:
            return b""
        root.mkdir(parents=True, exist_ok=True)
        encoded = base64.urlsafe_b64encode(secrets.token_bytes(32))
        write_secret_file_exclusive(target, encoded)
    try:
        return _decode_sso_key_bytes(target.read_bytes())
    except OSError:
        return b""


def _extract_user_claim(user: Any, key: str, default: str = "") -> str:
    if isinstance(user, Mapping):
        val = user.get(key, default)
    else:
        val = getattr(user, key, default)
    return str(val or default).strip()


def issue_nyayaflow_sso_token(
    user: Any,
    storage_root: Path,
    *,
    ttl_seconds: int = 120,
) -> str:
    """
    Issues a short-lived HMAC-SHA256 signed SSO handoff token (`<payload>.<sig>`)
    for launching Dedicated NyayaFlow Node 3 from Node 1 over `/nyayaflow/?nf_sso=...`.
    """
    key = get_or_create_nyayaflow_sso_key(storage_root, allow_create=True)
    if not key:
        raise RuntimeError("Unable to initialize NyayaFlow SSO signing key.")
    ttl = max(30, min(600, int(ttl_seconds)))
    now_i = int(time.time())
    payload = {
        "v": 1,
        "iss": "klingua-node1",
        "aud": "nyayaflow-node3",
        "iat": now_i,
        "exp": now_i + ttl,
        "jti": secrets.token_hex(8),
        "username": _extract_user_claim(user, "username"),
        "email": _extract_user_claim(user, "email").lower(),
        "full_name": _extract_user_claim(user, "full_name"),
        "role": (_extract_user_claim(user, "role", "member") or "member").lower(),
        "tenant_id": _extract_user_claim(user, "tenant_id"),
    }
    payload_b64 = _b64u_encode(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    sig = hmac.new(key, payload_b64.encode("ascii"), hashlib.sha256).digest()
    return f"{payload_b64}.{_b64u_encode(sig)}"


def verify_nyayaflow_sso_token(
    token: str,
    storage_root: Path,
    *,
    now: Optional[float] = None,
    check_replay: bool = True,
) -> Optional[Dict[str, Any]]:
    """
    Verifies signature, audience, expiry, required claims, and single-use `jti` replay guard
    for a Node 1 -> Node 3 SSO handoff token. Returns the verified payload dict or `None`.
    """
    raw = str(token or "").strip()
    if not raw or raw.count(".") != 1:
        return None
    key = get_or_create_nyayaflow_sso_key(storage_root, allow_create=False)
    if not key:
        return None
    payload_b64, sig_b64 = raw.split(".", 1)
    if not payload_b64 or not sig_b64:
        return None
    try:
        expected_sig = _b64u_encode(hmac.new(key, payload_b64.encode("ascii"), hashlib.sha256).digest())
    except (ValueError, UnicodeEncodeError):
        return None
    if not hmac.compare_digest(expected_sig, sig_b64):
        return None
    try:
        payload = json.loads(_b64u_decode(payload_b64).decode("utf-8"))
    except (ValueError, TypeError, UnicodeDecodeError):
        return None
    if not isinstance(payload, dict):
        return None

    now_ts = float(time.time() if now is None else now)
    try:
        ver = int(payload.get("v") or 0)
        iat = float(payload.get("iat") or 0)
        exp = float(payload.get("exp") or 0)
    except (TypeError, ValueError):
        return None
    if ver != 1 or payload.get("aud") != "nyayaflow-node3":
        return None
    if iat > now_ts + 30.0 or exp < now_ts:
        return None

    jti = str(payload.get("jti") or "").strip()
    if not jti or not payload.get("username") or not payload.get("email") or not payload.get("tenant_id"):
        return None

    if check_replay:
        with _SSO_REPLAY_LOCK:
            expired_keys = [k for k, v in _USED_SSO_JTIS.items() if v < now_ts]
            for ek in expired_keys:
                _USED_SSO_JTIS.pop(ek, None)
            if jti in _USED_SSO_JTIS:
                return None
            _USED_SSO_JTIS[jti] = exp

    return payload


def is_valid_cookie_token_shape(token: str) -> bool:
    """Rejects empty, overly long, or malformed cookie token strings."""
    return bool(token and _SAFE_TOKEN_RE.fullmatch(str(token).strip()))


def extract_resumable_session_token(
    session_state: Mapping[str, Any],
    cookies: Optional[Mapping[str, Any]] = None,
    *,
    cookie_name: Optional[str] = None,
) -> Tuple[str, bool]:
    """
    Resolves the active session token:
      1. `session_state["auth_session_token"]` (active in-memory session) -> `(token, False)`
      2. `cookies[cookie_name]` (browser cookie after server restart/reload) -> `(token, True)`
      3. Otherwise -> `("", False)`
    """
    in_mem = str(session_state.get("auth_session_token") or "").strip()
    if in_mem:
        return in_mem, False

    ck_name = cookie_name or get_session_cookie_name()
    if cookies:
        raw_cookie = str(cookies.get(ck_name) or "").strip()
        if is_valid_cookie_token_shape(raw_cookie):
            return raw_cookie, True

    return "", False


def build_reconnect_watchdog_html(
    *,
    health_path: Optional[str] = None,
    poll_interval_ms: int = DEFAULT_POLL_INTERVAL_MS,
    timeout_ms: int = DEFAULT_FETCH_TIMEOUT_MS,
    offline_threshold: int = DEFAULT_OFFLINE_THRESHOLD,
    reload_cooldown_ms: int = DEFAULT_RELOAD_COOLDOWN_MS,
) -> str:
    """
    Returns an idempotent HTML/JS snippet injected via `st.components.v1.html(..., height=0)`.
    Attaches a singleton watchdog onto `window.parent.__localaiReconnectWatchdog` so
    Streamlit reruns never stack duplicate timers.

    CPU-VPS Hardened:
      - 10s poll interval, 8s timeout, 4 consecutive genuine failures before banner
      - Ignores transient `AbortError` slow-CPU timeouts during heavy IndicTrans2/OCR work
      - Enforces a 60-second reload cooldown (`localai_last_reload_ts`) to prevent reload loops
    """
    effective_health = health_path if health_path is not None else get_health_path()
    safe_health = json.dumps(str(effective_health or "/_stcore/health"))
    safe_poll = max(4000, min(60000, int(poll_interval_ms)))
    safe_timeout = max(2500, min(20000, int(timeout_ms)))
    safe_thresh = max(2, min(10, int(offline_threshold)))
    safe_cooldown = max(15000, min(300000, int(reload_cooldown_ms)))

    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"/></head><body style="margin:0;padding:0;">
<script>
(function() {{
  var P;
  try {{ P = window.parent || window; }} catch (e) {{ P = window; }}
  if (!P || P.__localaiReconnectWatchdog) return;

  var HEALTH_URL = {safe_health};
  var POLL_MS = {safe_poll};
  var TIMEOUT_MS = {safe_timeout};
  var THRESHOLD = {safe_thresh};
  var RELOAD_COOLDOWN_MS = {safe_cooldown};

  var failCount = 0;
  var wasOffline = false;
  var reloading = false;
  var checkAttempts = 0;

  function canReloadNow() {{
    try {{
      var lastTs = parseInt(P.sessionStorage.getItem("localai_last_reload_ts") || "0", 10);
      if (lastTs && (Date.now() - lastTs) < RELOAD_COOLDOWN_MS) {{
        return false;
      }}
    }} catch (e) {{}}
    return true;
  }}

  function markReloadNow() {{
    try {{
      P.sessionStorage.setItem("localai_last_reload_ts", String(Date.now()));
      P.sessionStorage.setItem("localai_reconnected_ts", String(Date.now()));
    }} catch (e) {{}}
  }}

  function ensureBanner() {{
    var doc = P.document;
    if (!doc || !doc.body) return null;
    var el = doc.getElementById("localai-reconnect-banner");
    if (!el) {{
      el = doc.createElement("div");
      el.id = "localai-reconnect-banner";
      el.style.cssText = [
        "position:fixed",
        "top:12px",
        "left:50%",
        "transform:translateX(-50%)",
        "z-index:2147483647",
        "display:none",
        "align-items:center",
        "gap:10px",
        "padding:10px 18px",
        "border-radius:999px",
        "font-family:system-ui,-apple-system,sans-serif",
        "font-size:13.5px",
        "font-weight:600",
        "box-shadow:0 8px 28px rgba(0,0,0,0.28)",
        "border:1px solid rgba(255,255,255,0.18)",
        "background:#1e293b",
        "color:#f8fafc"
      ].join(";");
      var msg = doc.createElement("span");
      msg.id = "localai-reconnect-msg";
      var btn = doc.createElement("button");
      btn.type = "button";
      btn.textContent = "Reconnect Now";
      btn.style.cssText = [
        "background:#3b82f6",
        "color:#ffffff",
        "border:none",
        "border-radius:999px",
        "padding:4px 12px",
        "font-size:12px",
        "font-weight:600",
        "cursor:pointer"
      ].join(";");
      btn.onclick = function() {{ markReloadNow(); P.location.reload(); }};
      el.appendChild(msg);
      el.appendChild(btn);
      doc.body.appendChild(el);
    }}
    return el;
  }}

  function showBanner(text, okMode) {{
    var el = ensureBanner();
    if (!el) return;
    el.style.display = "flex";
    el.style.background = okMode ? "#14532d" : "#1e293b";
    var msg = P.document.getElementById("localai-reconnect-msg");
    if (msg) msg.textContent = text;
  }}

  function hideBanner() {{
    try {{
      var el = P.document.getElementById("localai-reconnect-banner");
      if (el) el.style.display = "none";
    }} catch (e) {{}}
  }}

  function probeHealth() {{
    if (reloading) return;
    if (P.document && P.document.visibilityState === "hidden") return;
    var ctrl = (typeof AbortController !== "undefined") ? new AbortController() : null;
    var timedOut = false;
    var timer = ctrl ? setTimeout(function() {{ timedOut = true; try {{ ctrl.abort(); }} catch (e) {{}} }}, TIMEOUT_MS) : null;

    fetch(HEALTH_URL + "?_t=" + Date.now(), {{
      method: "GET",
      cache: "no-store",
      credentials: "same-origin",
      signal: ctrl ? ctrl.signal : undefined
    }}).then(function(resp) {{
      if (timer) clearTimeout(timer);
      if (resp && resp.ok) {{
        if (wasOffline) {{
          wasOffline = false;
          failCount = 0;
          checkAttempts = 0;
          if (canReloadNow()) {{
            reloading = true;
            showBanner("✅ Server is back online — reconnecting your session...", true);
            markReloadNow();
            setTimeout(function() {{ P.location.reload(); }}, 500);
          }} else {{
            hideBanner();
          }}
        }} else {{
          failCount = 0;
          checkAttempts = 0;
          hideBanner();
        }}
      }} else if (resp && (resp.status === 502 || resp.status === 503 || resp.status === 504)) {{
        onFailure();
      }}
    }}).catch(function(err) {{
      if (timer) clearTimeout(timer);
      // Do NOT treat slow CPU AbortError timeouts during heavy ML inference as a server crash!
      if (timedOut || (err && err.name === "AbortError")) {{
        return;
      }}
      onFailure();
    }});
  }}

  function onFailure() {{
    failCount += 1;
    if (failCount >= THRESHOLD) {{
      wasOffline = true;
      checkAttempts += 1;
      showBanner(
        "🔄 Server restarting or offline — will reconnect automatically (check #" + checkAttempts + ")",
        false
      );
    }}
  }}

  P.addEventListener("offline", function() {{
    failCount = THRESHOLD;
    wasOffline = true;
    showBanner("🔄 Connection lost — waiting for server to come back online...", false);
  }});
  P.addEventListener("online", function() {{
    if (wasOffline) probeHealth();
  }});

  var intervalId = P.setInterval(probeHealth, POLL_MS);
  P.__localaiReconnectWatchdog = {{
    intervalId: intervalId,
    probeNow: probeHealth
  }};
}})();
</script>
</body></html>"""


def build_session_cookie_sync_html(
    *,
    action: str,
    token: str = "",
    max_age_sec: int = DEFAULT_COOKIE_MAX_AGE_SEC,
    cookie_name: Optional[str] = None,
    cookie_path: Optional[str] = None,
) -> str:
    """
    Returns an HTML/JS snippet that safely sets (`action="set"`) or clears (`action="clear"`)
    the `SameSite=Strict` session resume cookie on `window.parent.document`.
    """
    ck_name = cookie_name or get_session_cookie_name()
    ck_path = cookie_path or get_session_cookie_path()
    norm_action = (action or "clear").strip().lower()
    if norm_action == "set" and is_valid_cookie_token_shape(token):
        safe_tok = json.dumps(str(token).strip())
        safe_age = max(60, min(604800, int(max_age_sec)))
        js_body = (
            f"var tok = {safe_tok};"
            f"var sec = (P.location && P.location.protocol === 'https:') ? '; Secure' : '';"
            f"P.document.cookie = '{ck_name}=' + encodeURIComponent(tok) "
            f"+ '; Path={ck_path}; Max-Age={safe_age}; SameSite=Strict' + sec;"
        )
    else:
        js_body = (
            f"P.document.cookie = '{ck_name}=; Path={ck_path}; Max-Age=0; SameSite=Strict';"
        )

    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"/></head><body style="margin:0;padding:0;">
<script>
(function() {{
  try {{
    var P = window.parent || window;
    if (P && P.document) {{
      {js_body}
    }}
  }} catch (e) {{}}
}})();
</script>
</body></html>"""


def render_html_iframe(st_module: Any, html_content: str, *, height: int = 480) -> None:
    """
    Renders trusted inline HTML via `st.iframe` (Streamlit >= 1.5x/1.68) with automatic
    fallback to `streamlit.components.v1.html` on older Streamlit versions.

    Notes for Streamlit 1.68+:
      - `st.iframe` rejects `height=0` with `StreamlitInvalidHeightError`, so heights are
        clamped to `max(1, int(height))`.
      - `st.iframe` does not accept a `scrolling` kwarg (it sets `scrolling=True` internally).
    """
    raw_html = str(html_content or "")
    if hasattr(st_module, "iframe"):
        st_module.iframe(raw_html, height=max(1, int(height)))
        return
    import streamlit.components.v1 as _st_components

    _st_components.html(raw_html, height=int(height), scrolling=int(height) > 1)
