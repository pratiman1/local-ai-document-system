"""
services/health_api.py
----------------------
Master Upgrade Phase 2: Pure-Stdlib Loopback HTTP Health & Durable Jobs Sidecar.

Exposes:
- `GET /api/health` — Live JSON status for SQLite DB, Background Worker, Storage (Local + Spaces),
  and Active AI Provider (via RuntimeSecretsService; zero secrets ever exposed).
- `GET /api/jobs/active-and-recent?tenant_id=...` — Tenant-scoped active, paused, and recent
  jobs for re-login bootstrap or external monitors (guarded by `X-Internal-Token` when set).

Strictly bound to `127.0.0.1` by default; 100% pure-Python stdlib — zero FastAPI, zero PySide6, zero `ui/` imports.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import mimetypes
import os
import shutil
import sqlite3
import time
import urllib.parse
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional

_PROCESS_START_MONO = time.monotonic()
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _get_download_signing_secret(secret: Optional[str] = None) -> bytes:
    raw = (secret if secret is not None else os.environ.get("LOCALAI_DOWNLOAD_SECRET") or os.environ.get("LOCALAI_INTERNAL_TOKEN") or "localai-klingua-dl-v1").strip()
    return hashlib.sha256(raw.encode("utf-8")).digest()


def mint_download_token(
    *,
    file_path: str | Path,
    tenant_id: str,
    filename: str = "",
    ttl_seconds: int = 900,
    secret: Optional[str] = None,
) -> str:
    """Mints an HMAC-SHA256 signed short-lived download token bound to tenant_id and file_path."""
    payload = {
        "p": str(Path(file_path).resolve()),
        "t": str(tenant_id or "").strip(),
        "f": str(filename or Path(file_path).name),
        "e": int(time.time()) + max(30, min(86400, int(ttl_seconds))),
    }
    raw_b64 = base64.urlsafe_b64encode(json.dumps(payload, separators=(",", ":")).encode("utf-8")).decode("ascii")
    sig = hmac.new(_get_download_signing_secret(secret), raw_b64.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{raw_b64}.{sig}"


def verify_download_token(
    token: str,
    *,
    storage_root: Optional[Path] = None,
    secret: Optional[str] = None,
) -> tuple[bool, Optional[Path], str, str]:
    """
    Verifies a signed download token (HMAC, expiry, file existence, and strict tenant storage containment).
    Returns `(ok, resolved_path, filename, error_message)`.
    """
    parts = str(token or "").strip().split(".")
    if len(parts) != 2:
        return False, None, "", "Malformed download token."
    raw_b64, got_sig = parts
    exp_sig = hmac.new(_get_download_signing_secret(secret), raw_b64.encode("ascii"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(got_sig, exp_sig):
        return False, None, "", "Invalid download signature."
    try:
        payload = json.loads(base64.urlsafe_b64decode(raw_b64.encode("ascii")).decode("utf-8"))
    except Exception:
        return False, None, "", "Corrupted token payload."
    if int(payload.get("e") or 0) < int(time.time()):
        return False, None, "", "Download link expired."
    tid = str(payload.get("t") or "").strip()
    fpath = Path(str(payload.get("p") or "")).resolve()
    fname = Path(str(payload.get("f") or fpath.name)).name
    eff_root = (Path(storage_root) if storage_root is not None else (PROJECT_ROOT / "storage")).resolve()
    # Strictly enforce file is inside storage_root (and under tenant directory when tenant_id is set)
    if not fpath.is_relative_to(eff_root):
        return False, None, "", "Forbidden: path outside storage root."
    if tid and tid not in fpath.parts:
        return False, None, "", "Forbidden: tenant mismatch."
    if not fpath.is_file():
        return False, None, "", "File not found on disk."
    return True, fpath, fname, ""


def build_health_payload(
    *,
    db_path: Optional[Path] = None,
    storage_root: Optional[Path] = None,
    bg_runner: Optional[Any] = None,
    runtime_secrets: Optional[Any] = None,
) -> Dict[str, Any]:
    """Computes a comprehensive, zero-secret health snapshot across DB, Worker, Storage & AI."""
    # 1. SQLite DB check
    eff_db = Path(db_path) if db_path is not None else (PROJECT_ROOT / "storage" / "localai_app.db")
    db_ok = False
    db_journal = "unknown"
    db_err = ""
    try:
        eff_db.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(eff_db), timeout=2.0)
        try:
            row = conn.execute("PRAGMA journal_mode;").fetchone()
            db_journal = str(row[0]) if row else "unknown"
            conn.execute("SELECT 1;").fetchone()
            db_ok = True
        finally:
            conn.close()
    except Exception as exc:
        db_err = type(exc).__name__

    # 2. Storage check (Local disk + DO Spaces configured flag)
    eff_storage = Path(storage_root) if storage_root is not None else (PROJECT_ROOT / "storage")
    eff_storage.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(str(eff_storage))
    disk_free_gb = round(usage.free / (1024.0 ** 3), 2)
    disk_pct = round(((usage.total - usage.free) / max(1, usage.total)) * 100.0, 1)

    spaces_configured = False
    ai_summary: Dict[str, Any] = {"active_provider": "human_only", "status": "unknown"}
    try:
        rts = runtime_secrets
        if rts is None:
            from services.runtime_secrets import get_runtime_secrets_service
            rts = get_runtime_secrets_service()
        spaces_configured = rts.get_spaces_client() is not None
        ai_summary = rts.get_active_ai_subsystem_summary()
    except Exception as exc:
        ai_summary = {"active_provider": "fallback", "status": f"probe_error:{type(exc).__name__}"}

    # 3. Durable Background Worker check
    worker_info: Dict[str, Any] = {"status": "ready", "active_jobs": 0, "paused_jobs": 0, "interrupted_jobs": 0}
    try:
        runner = bg_runner
        if runner is None:
            from services.background_job_runner import get_default_background_job_runner
            runner = get_default_background_job_runner()
        # Inspect in-memory job states safely under lock
        with runner._lock:
            jobs = list(runner._jobs.values())
        worker_info["active_jobs"] = sum(
            1 for j in jobs if j.get("status") in ("queued", "running", "pausing", "resuming", "stopping")
        )
        worker_info["paused_jobs"] = sum(1 for j in jobs if j.get("status") == "paused")
        worker_info["interrupted_jobs"] = sum(1 for j in jobs if j.get("status") == "interrupted")
        worker_info["total_tracked_jobs"] = len(jobs)
    except Exception as exc:
        worker_info["status"] = f"degraded:{type(exc).__name__}"

    indic_shaping: Dict[str, Any] = {"harfbuzz_pdf_active": False, "pil_raqm_active": False, "fonts_by_script": {}}
    try:
        from exporters.layout_math import check_indic_shaping_readiness
        indic_shaping = check_indic_shaping_readiness()
    except Exception as exc:
        indic_shaping["error"] = type(exc).__name__

    overall_healthy = bool(db_ok and disk_free_gb >= 0.5)
    return {
        "status": "healthy" if overall_healthy else "degraded",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "uptime_s": round(time.monotonic() - _PROCESS_START_MONO, 1),
        "db": {
            "ok": db_ok,
            "path": str(eff_db.name),
            "journal_mode": db_journal,
            "error": db_err,
        },
        "worker": worker_info,
        "storage": {
            "ok": disk_free_gb >= 0.5,
            "disk_free_gb": disk_free_gb,
            "disk_used_percent": disk_pct,
            "spaces_configured": spaces_configured,
        },
        "active_ai_provider": ai_summary,
        "indic_shaping": indic_shaping,
    }


def dispatch_health_request(
    path: str,
    *,
    headers: Optional[Dict[str, str]] = None,
    db_path: Optional[Path] = None,
    storage_root: Optional[Path] = None,
    bg_runner: Optional[Any] = None,
    runtime_secrets: Optional[Any] = None,
    expected_token: str = "",
) -> tuple[int, Dict[str, Any]]:
    """Pure-Python HTTP request dispatcher for `/api/health` and `/api/jobs/active-and-recent` (zero-socket testable)."""
    parsed = urllib.parse.urlparse(path or "/")
    hdrs = {str(k).lower(): str(v) for k, v in (headers or {}).items()}

    if parsed.path == "/api/health":
        payload = build_health_payload(
            db_path=db_path,
            storage_root=storage_root,
            bg_runner=bg_runner,
            runtime_secrets=runtime_secrets,
        )
        return (200 if payload["status"] == "healthy" else 503), payload

    if parsed.path == "/api/jobs/active-and-recent":
        if expected_token:
            got = hdrs.get("x-internal-token", "").strip()
            if not hmac.compare_digest(got, expected_token):
                return 403, {"error": "Forbidden: invalid or missing X-Internal-Token."}
        qs = urllib.parse.parse_qs(parsed.query)
        tenant_id = (qs.get("tenant_id") or [""])[0].strip()
        if not tenant_id:
            return 400, {"error": "Missing required query parameter: tenant_id"}
        try:
            runner = bg_runner
            if runner is None:
                from services.background_job_runner import get_default_background_job_runner
                runner = get_default_background_job_runner()
            jobs = runner.list_jobs(tenant_id, include_page_bodies=False)
            return 200, {"tenant_id": tenant_id, "jobs": jobs}
        except Exception as exc:
            return 500, {"error": f"Failed to query jobs: {type(exc).__name__}"}

    return 404, {"error": "Not Found"}


def create_health_api_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8502,
    db_path: Optional[Path] = None,
    storage_root: Optional[Path] = None,
    bg_runner: Optional[Any] = None,
    runtime_secrets: Optional[Any] = None,
    internal_token: Optional[str] = None,
) -> ThreadingHTTPServer:
    """Creates a loopback-only stdlib HTTP server serving `/api/health` and `/api/jobs/active-and-recent`."""
    if host not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError(f"Health API must bind strictly to loopback (got '{host}').")

    expected_token = (
        internal_token
        if internal_token is not None
        else (os.environ.get("LOCALAI_INTERNAL_TOKEN") or "").strip()
    )

    class _HealthHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return  # Quiet structured server

        def _send_json(self, code: int, obj: Dict[str, Any]) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path or "/")
            if parsed.path == "/api/download":
                qs = urllib.parse.parse_qs(parsed.query)
                tok = (qs.get("token") or [""])[0].strip()
                ok, fpath, fname, err_msg = verify_download_token(
                    tok,
                    storage_root=storage_root,
                    secret=expected_token or None,
                )
                if not ok or fpath is None:
                    self._send_json(403 if "Forbidden" in err_msg or "signature" in err_msg else 404, {"error": err_msg})
                    return
                fsize = fpath.stat().st_size
                mime, _ = mimetypes.guess_type(fname)
                safe_name = fname.replace('"', "").replace("\r", "").replace("\n", "")
                self.send_response(200)
                self.send_header("Content-Type", mime or "application/octet-stream")
                self.send_header("Content-Disposition", f'attachment; filename="{safe_name}"')
                self.send_header("Content-Length", str(fsize))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                with fpath.open("rb") as fh:
                    while True:
                        chunk = fh.read(65536)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                return
            code, obj = dispatch_health_request(
                self.path,
                headers=dict(self.headers.items()),
                db_path=db_path,
                storage_root=storage_root,
                bg_runner=bg_runner,
                runtime_secrets=runtime_secrets,
                expected_token=expected_token,
            )
            self._send_json(code, obj)

    return ThreadingHTTPServer((host, int(port)), _HealthHandler)
