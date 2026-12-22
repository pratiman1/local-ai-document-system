"""
services/google_auth.py
-----------------------
Phase 11: Google Sign-In (OAuth 2.0 + OIDC + PKCE + CSRF State) Adapter.

Configuration (environment variables):
  - GOOGLE_OAUTH_CLIENT_ID
  - GOOGLE_OAUTH_CLIENT_SECRET
  - GOOGLE_OAUTH_REDIRECT_URI (e.g. http://localhost:8501)

Security Guarantees:
- Generates cryptographic `state` (stored ONLY as SHA-256 hash in SQLite `oauth_states`
  with 10-minute TTL and atomic single-use consumption) + PKCE `S256` `code_verifier`/`code_challenge`.
- Verifies `id_token` claims (`iss`, `aud`, `exp`, `email_verified is True`, non-empty `sub` & `email`).
- Injectable `token_exchanger` and `id_token_verifier` for 100% offline unit testing.
- Degrades gracefully when env vars are unset (`is_google_oauth_configured() -> False`).
- 100% pure-Python — zero PySide6 or `ui/` imports.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
import time
import urllib.parse
import urllib.request
from services.safe_http import urlopen_no_redirect
from typing import Any, Callable, Dict, Optional, Tuple

from services.auth_db import AuthDatabase, AuthError, AuthenticatedUser

GOOGLE_AUTH_ENDPOINT = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_ENDPOINT = "https://oauth2.googleapis.com/token"
GOOGLE_TOKENINFO_ENDPOINT = "https://oauth2.googleapis.com/tokeninfo"
VALID_GOOGLE_ISSUERS = frozenset({"https://accounts.google.com", "accounts.google.com"})


def get_google_oauth_config() -> Dict[str, str]:
    return {
        "client_id": os.environ.get("GOOGLE_OAUTH_CLIENT_ID", "").strip(),
        "client_secret": os.environ.get("GOOGLE_OAUTH_CLIENT_SECRET", "").strip(),
        "redirect_uri": os.environ.get("GOOGLE_OAUTH_REDIRECT_URI", "").strip(),
    }


def is_google_oauth_configured() -> bool:
    cfg = get_google_oauth_config()
    return bool(cfg["client_id"] and cfg["client_secret"] and cfg["redirect_uri"])


def _sha256_hex(val: str) -> str:
    return hashlib.sha256((val or "").encode("utf-8")).hexdigest()


def _pkce_s256_challenge(code_verifier: str) -> str:
    digest = hashlib.sha256(code_verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def build_authorization_url(auth_db: AuthDatabase) -> str:
    """
    Generates a cryptographic CSRF `state` and PKCE `code_verifier`/`code_challenge`,
    persists `sha256(state)` + `code_verifier` in `oauth_states` (10-min TTL), and
    returns the Google OAuth 2.0 authorization URL.
    """
    cfg = get_google_oauth_config()
    if not (cfg["client_id"] and cfg["client_secret"] and cfg["redirect_uri"]):
        raise AuthError("Google Sign-In is not configured on this server.")

    raw_state = secrets.token_urlsafe(32)
    code_verifier = secrets.token_urlsafe(64)
    code_challenge = _pkce_s256_challenge(code_verifier)

    auth_db.store_oauth_state(_sha256_hex(raw_state), code_verifier, ttl_minutes=10)

    params = {
        "client_id": cfg["client_id"],
        "redirect_uri": cfg["redirect_uri"],
        "response_type": "code",
        "scope": "openid email profile",
        "state": raw_state,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
        "access_type": "online",
        "prompt": "select_account",
    }
    return f"{GOOGLE_AUTH_ENDPOINT}?{urllib.parse.urlencode(params)}"


def _default_exchange_code_for_tokens(
    *,
    code: str,
    code_verifier: str,
    client_id: str,
    client_secret: str,
    redirect_uri: str,
) -> Dict[str, Any]:
    form_data = urllib.parse.urlencode({
        "code": code,
        "client_id": client_id,
        "client_secret": client_secret,
        "redirect_uri": redirect_uri,
        "grant_type": "authorization_code",
        "code_verifier": code_verifier,
    }).encode("utf-8")
    req = urllib.request.Request(
        GOOGLE_TOKEN_ENDPOINT,
        data=form_data,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    try:
        with urlopen_no_redirect(req, timeout=15.0) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        raise AuthError(f"Google OAuth token exchange failed: {type(exc).__name__}") from exc


def _default_verify_id_token(id_token_str: str, client_id: str) -> Dict[str, Any]:
    """
    Verifies Google ID token using `google.oauth2.id_token` if installed,
    or falls back to Google's official HTTPS tokeninfo endpoint.
    """
    try:
        from google.auth.transport import requests as google_requests  # type: ignore
        from google.oauth2 import id_token as google_id_token  # type: ignore

        return dict(
            google_id_token.verify_oauth2_token(
                id_token_str,
                google_requests.Request(),
                client_id,
            )
        )
    except ImportError:
        pass
    except Exception as exc:
        raise AuthError(f"Google ID token verification failed: {exc}") from exc

    url = f"{GOOGLE_TOKENINFO_ENDPOINT}?{urllib.parse.urlencode({'id_token': id_token_str})}"
    try:
        with urlopen_no_redirect(url, timeout=15.0) as resp:
            claims = json.loads(resp.read().decode("utf-8"))
            if isinstance(claims.get("email_verified"), str):
                claims["email_verified"] = claims["email_verified"].lower() == "true"
            if isinstance(claims.get("exp"), str) and claims["exp"].isdigit():
                claims["exp"] = int(claims["exp"])
            return claims
    except Exception as exc:
        raise AuthError(f"Google ID token verification failed: {type(exc).__name__}") from exc


def validate_google_id_claims(claims: Dict[str, Any], *, expected_client_id: str) -> Dict[str, Any]:
    """Strictly validates verified Google OIDC claims fail-closed."""
    if not isinstance(claims, dict):
        raise AuthError("Invalid Google ID token claims.")
    iss = str(claims.get("iss") or "").strip()
    if iss not in VALID_GOOGLE_ISSUERS:
        raise AuthError("Invalid Google token issuer.")
    aud = str(claims.get("aud") or "").strip()
    if not expected_client_id or aud != expected_client_id:
        raise AuthError("Google token audience mismatch.")
    try:
        exp = float(claims.get("exp", 0))
    except (TypeError, ValueError) as exc:
        raise AuthError("Invalid Google token expiration.") from exc
    if exp <= time.time():
        raise AuthError("Google ID token has expired.")
    if claims.get("email_verified") is not True:
        raise AuthError("Google account email is not verified.")
    sub = str(claims.get("sub") or "").strip()
    email = str(claims.get("email") or "").strip().lower()
    if not sub or not email:
        raise AuthError("Google ID token missing required subject or email.")
    return {
        "sub": sub,
        "email": email,
        "name": str(claims.get("name") or "").strip(),
    }


def handle_oauth_callback(
    auth_db: AuthDatabase,
    *,
    code: str,
    state: str,
    token_exchanger: Optional[Callable[..., Dict[str, Any]]] = None,
    id_token_verifier: Optional[Callable[[str, str], Dict[str, Any]]] = None,
) -> Tuple[AuthenticatedUser, str]:
    """
    Handles Google OAuth2 callback:
      1. Atomically validates & consumes single-use CSRF `state` from `oauth_states`.
      2. Exchanges `code` + PKCE `code_verifier` for tokens.
      3. Verifies `id_token` claims (`iss`, `aud`, `exp`, `email_verified`, `sub`, `email`).
      4. Upserts/links user in SQLite (enforcing domain allowlist & `is_active`).
      5. Issues a standard session token and returns `(user, raw_session_token)`.
    """
    cfg = get_google_oauth_config()
    if not (cfg["client_id"] and cfg["client_secret"] and cfg["redirect_uri"]):
        raise AuthError("Google Sign-In is not configured on this server.")
    if not (code or "").strip() or not (state or "").strip():
        raise AuthError("Missing OAuth authorization code or state.")

    code_verifier = auth_db.consume_oauth_state(_sha256_hex(state.strip()))
    if not code_verifier:
        raise AuthError("Invalid, expired, or already-used OAuth state. Please try signing in again.")

    exchanger = token_exchanger or _default_exchange_code_for_tokens
    token_resp = exchanger(
        code=code.strip(),
        code_verifier=code_verifier,
        client_id=cfg["client_id"],
        client_secret=cfg["client_secret"],
        redirect_uri=cfg["redirect_uri"],
    )
    id_token_str = str((token_resp or {}).get("id_token") or "").strip()
    if not id_token_str:
        raise AuthError("Google token response did not include an id_token.")

    verifier = id_token_verifier or _default_verify_id_token
    raw_claims = verifier(id_token_str, cfg["client_id"])
    clean_claims = validate_google_id_claims(raw_claims, expected_client_id=cfg["client_id"])

    user = auth_db.upsert_google_user(
        google_sub=clean_claims["sub"],
        email=clean_claims["email"],
        full_name=clean_claims["name"],
    )
    session_token = auth_db.create_session(user)
    return user, session_token
