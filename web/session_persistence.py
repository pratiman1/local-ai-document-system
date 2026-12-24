"""
web/session_persistence.py
--------------------------
Priority 2: HMAC-SHA256 Signed F5-Persistent Login Session Restore &
Quality Sign-Off Report Builder Helper.

Guarantees:
- Never exposes passwords, user emails, or API keys in URL query params.
- Signs an opaque `{"st": session_token, "exp": unix_ts}` payload with a per-host
  256-bit HMAC key (`0600` file outside web root or `VAULT_MASTER_KEY`).
- Always re-validates the restored token against `auth_db.verify_session(...)`.
- Clears immediately on Sign Out or invalid/expired token.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from services.admin_vault import write_secret_file_exclusive
from services.book_quality_state import page_state
from services.humanizer_engine import build_quality_signoff_report

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def url_resume_token_enabled() -> bool:
    """
    Whether the signed resume token may travel in the `?sid=` URL query string.

    A URL is copied, bookmarked, shared, sent in Referer headers and written to proxy/browser history, so a
    bearer token there is a leak. The `localai_sid` SameSite cookie already restores sessions on F5 and after
    a server restart, so in server mode the URL token is OFF (and any `?sid=` already in a URL is ignored and
    stripped). Desktop mode (single user, loopback) keeps it. Override with LOCALAI_URL_RESUME_TOKEN=1/0.
    """
    override = (os.environ.get("LOCALAI_URL_RESUME_TOKEN") or "").strip().lower()
    if override in ("1", "true", "yes", "on"):
        return True
    if override in ("0", "false", "no", "off"):
        return False
    return os.environ.get("APP_EXECUTION_MODE", "").strip().lower() != "server"


def get_or_create_session_hmac_key(key_path: Optional[Path] = None) -> bytes:
    """Returns a 32-byte HMAC signing key from env or a `0600` file in storage."""
    env_k = (os.environ.get("VAULT_MASTER_KEY") or "").strip()
    if env_k:
        return hashlib.sha256(env_k.encode("utf-8")).digest()
    kp = Path(key_path) if key_path is not None else (PROJECT_ROOT / "storage" / ".session_hmac.key")
    kp.parent.mkdir(parents=True, exist_ok=True)
    for _attempt in range(3):
        if kp.is_file():
            raw = kp.read_bytes()
            trimmed = raw.strip()
            # Historic behaviour: a hand-made key file with a trailing newline hashes the trimmed bytes.
            if len(trimmed) >= 32:
                return hashlib.sha256(trimmed).digest()
            if len(raw) >= 32:
                return hashlib.sha256(raw).digest()
            # Truncated/corrupt: replace it (a session key only invalidates logins, unlike the vault key).
            try:
                kp.unlink()
            except OSError:
                pass
        new_key = secrets.token_bytes(32)
        # Created 0600 from the first byte (no world-readable window) and never overwrites a key that
        # another process created concurrently.
        if write_secret_file_exclusive(kp, new_key):
            return hashlib.sha256(new_key).digest()
    raise RuntimeError(f"Could not create or read the session signing key at {kp}")


def issue_f5_resume_token(
    session_token: str,
    *,
    ttl_seconds: int = 86400,
    secret_key: Optional[bytes] = None,
    now_ts: Optional[float] = None,
) -> str:
    """Creates a compact URL-safe HMAC-SHA256 signed resume token for F5 browser refreshes."""
    if not (session_token or "").strip():
        return ""
    key = secret_key if secret_key is not None else get_or_create_session_hmac_key()
    now = float(now_ts) if now_ts is not None else time.time()
    payload = json.dumps({"st": session_token.strip(), "exp": int(now + max(60, int(ttl_seconds)))}, separators=(",", ":")).encode("utf-8")
    b64 = base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")
    sig = hmac.new(key, b64.encode("ascii"), hashlib.sha256).hexdigest()[:32]
    return f"{b64}.{sig}"


def verify_f5_resume_token(
    resume_token: str,
    *,
    secret_key: Optional[bytes] = None,
    now_ts: Optional[float] = None,
) -> Optional[str]:
    """Verifies signature & expiration in constant time and returns the inner `session_token` or None."""
    raw = (resume_token or "").strip()
    if "." not in raw:
        return None
    b64, got_sig = raw.rsplit(".", 1)
    if not b64 or not got_sig:
        return None
    key = secret_key if secret_key is not None else get_or_create_session_hmac_key()
    exp_sig = hmac.new(key, b64.encode("ascii"), hashlib.sha256).hexdigest()[:32]
    if not hmac.compare_digest(got_sig, exp_sig):
        return None
    try:
        pad = "=" * (-len(b64) % 4)
        obj = json.loads(base64.urlsafe_b64decode(b64 + pad).decode("utf-8"))
        st_val = str(obj.get("st") or "").strip()
        exp_ts = float(obj.get("exp") or 0)
        now = float(now_ts) if now_ts is not None else time.time()
        if not st_val or now > exp_ts:
            return None
        return st_val
    except Exception:
        return None


def build_signoff_report_from_lang_bundle(
    lang_bundle: Dict[str, Any],
    *,
    book_title: str = "Translated Book",
    source_lang: str = "eng",
    target_lang: str = "hin",
    tone_profile: str = "natural_book",
) -> Dict[str, Any]:
    """Converts a Step 3 language bundle's pages into a downloadable Quality & Sign-Off Report."""
    pages: Sequence[Dict[str, Any]] = lang_bundle.get("pages") or []
    blocks: List[Dict[str, Any]] = []
    for idx, p in enumerate(pages, start=1):
        pnum = int(p.get("page_number", idx))
        fl = int(p.get("fluency_score") or p.get("readability_score") or 95)
        is_open = page_state(p) != "ok"
        if is_open:
            fl = min(fl, 60)
        reverted = int(p.get("humanizer_reverted") or 0)
        polished = int(p.get("humanizer_polished") or 0)
        act = "reverted_to_raw" if reverted > 0 else ("polished" if polished > 0 else "unchanged")
        blocks.append({
            "block_id": f"page_{pnum}",
            "edit_action": act,
            "fluency_score": fl,
            "needs_human_review": bool(reverted > 0 or fl < 80 or is_open),
            "human_review_reason": (
                f"{reverted} paragraph(s) auto-reverted" if reverted > 0 else ("Fluency below 80" if fl < 80 else ("AI polish failed or was rejected" if is_open else ""))
            ),
        })
    return build_quality_signoff_report(
        blocks,
        book_title=book_title,
        source_lang=source_lang,
        target_lang=target_lang,
        provider_used=str(lang_bundle.get("engine_name") or "IndicTrans2 + Humanizer"),
        tone_profile=tone_profile,
    )
