"""
services/runtime_incident_store.py
----------------------------------
Layer 2 Self-Healing Telemetry: Persistent SQLite WAL Runtime Incident Store
with automatic secret redaction, incident deduplication, and suggested auto-fixes.

Replaces silent `except Exception: pass` blocks in critical paths with a 1-line,
never-raising `record_runtime_incident(...)` call so every suppressed failure
surfaces immediately inside `🛡️ Admin Governance → 🩺 Live Self-Diagnostic Center`.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

# "debug" marks a harmless note: a step that failed and has a fallback. It is kept, but is not an open incident.
_SEVERITIES = ("debug", "info", "warning", "error", "critical")

_SECRET_PATTERNS = (
    re.compile(r"\b(hf_[A-Za-z0-9]{10,})\b"),
    re.compile(r"\b(sk-[A-Za-z0-9_-]{12,})\b"),
    re.compile(r"\b(dop_v1_[A-Za-z0-9]{12,})\b"),
    re.compile(r"\b(Bearer\s+[A-Za-z0-9._-]{12,})\b", re.IGNORECASE),
    re.compile(r"(api[_-]?key\s*[=:]\s*)([^\s,;'\"]{8,})", re.IGNORECASE),
)


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sanitize_incident_message(raw: Any, max_len: int = 280) -> str:
    """Strips secret tokens/API keys and truncates error text safely."""
    txt = str(raw or "").strip()
    if not txt:
        return "Unknown runtime error"
    for pat in _SECRET_PATTERNS:
        if pat.groups >= 2:
            txt = pat.sub(r"\1[REDACTED]", txt)
        else:
            txt = pat.sub("[REDACTED]", txt)
    return txt[:max_len]


def suggest_fix_for_exception(error_type: str, message: str, module: str = "") -> str:
    """Maps common runtime errors to a concrete 1-line admin remediation."""
    et = (error_type or "").lower()
    low = f"{et} {(message or '').lower()} {(module or '').lower()}"
    if "attributeerror" in et or "has no attribute" in low:
        return "Run `./venv/bin/python -m services.code_self_audit` to locate and align the mismatched method name."
    if any(k in low for k in ("401", "403", "unauthorized", "api key", "budget")):
        return "Verify the API key, model slug, or RBAC monthly budget in Admin Governance → Cloud & AI Access Keys."
    if any(k in low for k in ("timeout", "timed out", "connection refused", "11434")):
        return "Check Local Ollama / DO Inference connectivity in Admin Governance → Cloud & AI Access Keys."
    if any(k in low for k in ("memory", "oom", "killed", "cuda")):
        return "Unload idle models in Sidebar or switch to `indictrans2` (200M) / sequential mode for this server's RAM."
    if any(k in low for k in ("tesseract", "ocr", "pymupdf", "fitz")):
        return "Run Admin Governance → Runtime Dependencies Preflight to verify OCR & PDF binaries."
    if any(k in low for k in ("spaces", "s3", "bucket", "nosuchkey")):
        return "Verify DigitalOcean Spaces credentials & bucket region in Admin Governance → Card 2."
    if any(k in low for k in ("sqlite", "database is locked", "operationalerror")):
        return "SQLite WAL lock contention detected — verify single Streamlit process is running on port 8501."
    if any(k in low for k in ("permission", "read-only", "no space left")):
        return "Check disk free space and file permissions under `storage/` on the server."
    return "Inspect the module/function in Admin Logs and re-run `./venv/bin/python -m services.code_self_audit`."


class RuntimeIncidentStore:
    """Thread-safe SQLite WAL store for deduplicated runtime incidents."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        base_storage = Path(__file__).resolve().parents[1] / "storage"
        self.db_path = Path(db_path) if db_path is not None else (base_storage / "runtime_incidents.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=8000;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS runtime_incidents (
                    id                TEXT PRIMARY KEY,
                    fingerprint       TEXT NOT NULL UNIQUE,
                    module            TEXT NOT NULL,
                    function_name     TEXT NOT NULL,
                    error_type        TEXT NOT NULL,
                    sanitized_message TEXT NOT NULL,
                    context           TEXT NOT NULL DEFAULT '',
                    severity          TEXT NOT NULL DEFAULT 'warning',
                    suggested_fix     TEXT NOT NULL DEFAULT '',
                    occurrence_count  INTEGER NOT NULL DEFAULT 1,
                    resolved          INTEGER NOT NULL DEFAULT 0,
                    first_seen        TEXT NOT NULL,
                    last_seen         TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_incidents_resolved_last
                    ON runtime_incidents (resolved, last_seen DESC);
                """
            )

    def record(
        self,
        module: str,
        function_name: str,
        exc: Any,
        *,
        context: str = "",
        severity: str = "warning",
    ) -> Optional[Dict[str, Any]]:
        """Records or increments a deduplicated runtime incident (redacts secrets automatically)."""
        clean_mod = str(module or "unknown").strip()[:120]
        clean_fn = str(function_name or "unknown").strip()[:120]
        err_type = type(exc).__name__ if isinstance(exc, BaseException) else "RuntimeWarning"
        msg = sanitize_incident_message(exc)
        clean_ctx = sanitize_incident_message(context, max_len=180) if context else ""
        sev = severity if severity in _SEVERITIES else "warning"
        fix = suggest_fix_for_exception(err_type, msg, clean_mod)
        fp_raw = f"{clean_mod}|{clean_fn}|{err_type}|{msg[:120]}"
        fp = hashlib.sha256(fp_raw.encode("utf-8")).hexdigest()[:24]
        now = _iso_now()

        with self._lock, self._connect() as conn:
            existing = conn.execute(
                "SELECT id, occurrence_count FROM runtime_incidents WHERE fingerprint = ?",
                (fp,),
            ).fetchone()
            if existing is not None:
                inc_id = str(existing["id"])
                conn.execute(
                    """
                    UPDATE runtime_incidents
                    SET occurrence_count = occurrence_count + 1,
                        sanitized_message = ?,
                        context = CASE WHEN ? != '' THEN ? ELSE context END,
                        severity = ?,
                        resolved = 0,
                        last_seen = ?
                    WHERE id = ?
                    """,
                    (msg, clean_ctx, clean_ctx, sev, now, inc_id),
                )
            else:
                inc_id = f"inc_{uuid.uuid4().hex[:10]}"
                conn.execute(
                    """
                    INSERT INTO runtime_incidents (
                        id, fingerprint, module, function_name, error_type,
                        sanitized_message, context, severity, suggested_fix,
                        occurrence_count, resolved, first_seen, last_seen
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 0, ?, ?)
                    """,
                    (inc_id, fp, clean_mod, clean_fn, err_type, msg, clean_ctx, sev, fix, now, now),
                )
            row = conn.execute("SELECT * FROM runtime_incidents WHERE id = ?", (inc_id,)).fetchone()
            return dict(row) if row else None

    def list_minor_notes(self, *, limit: int = 50) -> List[Dict[str, Any]]:
        """Open rows of severity "debug", newest first."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM runtime_incidents WHERE resolved = 0 AND severity = 'debug' ORDER BY last_seen DESC LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()
            return [dict(r) for r in rows]

    def list_incidents(self, *, include_resolved: bool = False, limit: int = 50) -> List[Dict[str, Any]]:
        """Open incidents without the minor notes; with `include_resolved`, every row."""
        with self._lock, self._connect() as conn:
            if include_resolved:
                rows = conn.execute(
                    "SELECT * FROM runtime_incidents ORDER BY resolved ASC, last_seen DESC LIMIT ?",
                    (max(1, int(limit)),),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM runtime_incidents WHERE resolved = 0 AND severity != 'debug' "
                    "ORDER BY last_seen DESC LIMIT ?",
                    (max(1, int(limit)),),
                ).fetchall()
            return [dict(r) for r in rows]

    def get_summary(self) -> Dict[str, Any]:
        with self._lock, self._connect() as conn:
            open_row = conn.execute(
                "SELECT COUNT(*) AS cnt, COALESCE(SUM(occurrence_count), 0) AS hits FROM runtime_incidents "
                "WHERE resolved = 0 AND severity != 'debug'"
            ).fetchone()
            minor_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM runtime_incidents WHERE resolved = 0 AND severity = 'debug'"
            ).fetchone()
            res_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM runtime_incidents WHERE resolved = 1"
            ).fetchone()
            return {
                "open_incidents": int(open_row["cnt"] or 0) if open_row else 0,
                "open_occurrences": int(open_row["hits"] or 0) if open_row else 0,
                "minor_notes": int(minor_row["cnt"] or 0) if minor_row else 0,
                "resolved_incidents": int(res_row["cnt"] or 0) if res_row else 0,
            }

    def resolve_incident(self, incident_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "UPDATE runtime_incidents SET resolved = 1, last_seen = ? WHERE id = ?",
                (_iso_now(), str(incident_id)),
            )
            return int(cur.rowcount or 0) > 0

    def clear_incidents(self, *, resolved_only: bool = True) -> int:
        with self._lock, self._connect() as conn:
            if resolved_only:
                cur = conn.execute("DELETE FROM runtime_incidents WHERE resolved = 1")
            else:
                cur = conn.execute("DELETE FROM runtime_incidents")
            return int(cur.rowcount or 0)


_DEFAULT_INCIDENT_STORE: Optional[RuntimeIncidentStore] = None
_INCIDENT_LOCK = threading.Lock()


def get_runtime_incident_store(db_path: Optional[Path] = None) -> RuntimeIncidentStore:
    global _DEFAULT_INCIDENT_STORE
    if db_path is not None:
        return RuntimeIncidentStore(db_path=db_path)
    with _INCIDENT_LOCK:
        if _DEFAULT_INCIDENT_STORE is None:
            _DEFAULT_INCIDENT_STORE = RuntimeIncidentStore()
        return _DEFAULT_INCIDENT_STORE


def record_runtime_incident(
    module: str,
    function_name: str,
    exc: Any,
    *,
    context: str = "",
    severity: str = "warning",
    store: Optional[RuntimeIncidentStore] = None,
) -> Optional[Dict[str, Any]]:
    """Never-raising 1-line helper to replace silent `except Exception: pass` blocks."""
    try:
        target = store if store is not None else get_runtime_incident_store()
        return target.record(module, function_name, exc, context=context, severity=severity)
    except Exception:
        return None
