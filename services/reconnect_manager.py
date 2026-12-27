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

import json
import re
from typing import Any, Mapping, Optional, Tuple

SESSION_COOKIE_NAME = "localai_sid"
DEFAULT_POLL_INTERVAL_MS = 10000
DEFAULT_FETCH_TIMEOUT_MS = 8000
DEFAULT_OFFLINE_THRESHOLD = 4
DEFAULT_RELOAD_COOLDOWN_MS = 60000
DEFAULT_COOKIE_MAX_AGE_SEC = 86400  # 24 hours (actual expiry still enforced by SQLite AuthDB)

_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9._\-~+=]{8,512}$")


def is_valid_cookie_token_shape(token: str) -> bool:
    """Rejects empty, overly long, or malformed cookie token strings."""
    return bool(token and _SAFE_TOKEN_RE.fullmatch(str(token).strip()))


def extract_resumable_session_token(
    session_state: Mapping[str, Any],
    cookies: Optional[Mapping[str, Any]] = None,
) -> Tuple[str, bool]:
    """
    Resolves the active session token:
      1. `session_state["auth_session_token"]` (active in-memory session) -> `(token, False)`
      2. `cookies["localai_sid"]` (browser cookie after server restart/reload) -> `(token, True)`
      3. Otherwise -> `("", False)`
    """
    in_mem = str(session_state.get("auth_session_token") or "").strip()
    if in_mem:
        return in_mem, False

    if cookies:
        raw_cookie = str(cookies.get(SESSION_COOKIE_NAME) or "").strip()
        if is_valid_cookie_token_shape(raw_cookie):
            return raw_cookie, True

    return "", False


def build_reconnect_watchdog_html(
    *,
    health_path: str = "/_stcore/health",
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
    safe_health = json.dumps(str(health_path or "/_stcore/health"))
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
) -> str:
    """
    Returns an HTML/JS snippet that safely sets (`action="set"`) or clears (`action="clear"`)
    the `SameSite=Strict; Path=/` session resume cookie on `window.parent.document`.
    """
    norm_action = (action or "clear").strip().lower()
    if norm_action == "set" and is_valid_cookie_token_shape(token):
        safe_tok = json.dumps(str(token).strip())
        safe_age = max(60, min(604800, int(max_age_sec)))
        js_body = (
            f"var tok = {safe_tok};"
            f"var sec = (P.location && P.location.protocol === 'https:') ? '; Secure' : '';"
            f"P.document.cookie = '{SESSION_COOKIE_NAME}=' + encodeURIComponent(tok) "
            f"+ '; Path=/; Max-Age={safe_age}; SameSite=Strict' + sec;"
        )
    else:
        js_body = (
            f"P.document.cookie = '{SESSION_COOKIE_NAME}=; Path=/; Max-Age=0; SameSite=Strict';"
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
