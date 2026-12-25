"""
services/durable_job_store.py
-----------------------------
Session-Independent Durable Background Job Ledger & Ordered Event Store (SQLite WAL).

Guarantees:
  - 100% decoupled from frontend sessions, JWT/cookie expiry, browser tab closes, or logout.
  - Dedicated SQLite WAL DB (`storage/durable_jobs.db`, `busy_timeout=10000`) with zero lock
    contention against AuthDB or NyayaFlowDB.
  - Strict `user_id` + `tenant_id` ownership enforcement on every read, event stream,
    Pause/Resume/Stop control, and artifact download.
  - Idempotent submission via `client_request_id` (prevents duplicate jobs on double-click/retry).
  - Atomic disk persistence for `input_payload`, `checkpoint.json`, and `final_output` so
    failed/interrupted jobs can resume from the exact last checkpoint without re-uploading.
  - Ordered event log (`background_job_events.seq_id`) for duplicate-free multi-tab replay.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

from services.legacy_paths import rebase_stored_paths  # noqa: E402

import json
import os
import re
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ACTIVE_STATUSES = frozenset({"QUEUED", "RUNNING", "PAUSING", "PAUSED", "RESUMING", "STOPPING"})
RESUMABLE_STATUSES = frozenset({"PAUSED", "FAILED", "STOPPED", "INTERRUPTED", "ACTION_REQUIRED"})
RECOVERY_NEEDED_STATUSES = frozenset({"ACTION_REQUIRED", "FAILED", "INTERRUPTED"})
REVIEW_READY_STATUSES = frozenset({"COMPLETED", "NEEDS_REVIEW"})
JOURNEY_STEP_FOR_STATUS: Dict[str, int] = {
    "INPUT_READY": 1,
    "QUEUED": 1,
    "RUNNING": 2,
    "PAUSING": 2,
    "PAUSED": 2,
    "RESUMING": 2,
    "STOPPING": 2,
    "STOPPED": 2,
    "ACTION_REQUIRED": 2,
    "FAILED": 2,
    "INTERRUPTED": 2,
    "COMPLETED": 3,
    "NEEDS_REVIEW": 3,
    "OUTCOME_READY": 4,
    "CLOSED": 5,
}
_SAFE_SEG_RE = re.compile(r"[^A-Za-z0-9_.\-]+")


class PublishGateBlockedError(RuntimeError):
    """Raised when a book attempts to transition to Final (`OUTCOME_READY`) or `CLOSED` while any of G1–G10 fails."""

    def __init__(self, verdict: Dict[str, Any]) -> None:
        self.verdict = dict(verdict or {})
        self.failing_gates = list(self.verdict.get("failing_gates") or [])
        msg = str(
            self.verdict.get("banner_message")
            or f"Export blocked: failing publish gates {self.failing_gates}"
        )
        super().__init__(msg)


_NO_PAGE_MESSAGE = "🚫 This book cannot be approved: no page of it has been translated yet. Translate it again first."


def _has_no_translated_page(row: Dict[str, Any]) -> bool:
    """True for a book that failed before its first page: nothing of its own could be delivered."""
    try:
        failure = json.loads(row.get("failure_checkpoint_json") or "{}")
        checkpoint = json.loads(row.get("checkpoint_json") or "{}")
    except ValueError:
        return False
    if not (failure or row.get("error_details")) or int(row.get("total_units") or 0) <= 0:
        return False
    return not (
        int(row.get("completed_units") or 0) > 0
        or row.get("final_output_path")
        or failure.get("succeeded_pages")
        or checkpoint.get("completed_pages")
        or checkpoint.get("released_languages")
    )


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_seg(raw: str, fallback: str = "item") -> str:
    clean = _SAFE_SEG_RE.sub("_", str(raw or "").strip()).strip("._-")
    return clean[:80] if clean else fallback


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        tmp.write_bytes(data)
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


class JobOwnershipError(PermissionError):
    """A job-store call tried to act on a job that belongs to a different user/tenant (or gave no owner)."""


def _owner_scope(
    expected_user_id: Optional[str],
    expected_tenant_id: Optional[str],
    *,
    required_in_server_mode: bool = False,
) -> Tuple[str, Tuple[str, ...]]:
    """SQL fragment + params that pin a statement to `(user_id, tenant_id)`.

    Mutators that only take a `job_id` used to trust the caller completely. They now accept the acting
    owner; when given, a job owned by anyone else behaves exactly like a missing job (no information leak).
    UI-facing mutators set `required_in_server_mode`, so in production an owner MUST be supplied.
    """
    has_u = expected_user_id is not None and str(expected_user_id).strip() != ""
    has_t = expected_tenant_id is not None and str(expected_tenant_id).strip() != ""
    if has_u != has_t:
        raise ValueError("expected_user_id and expected_tenant_id must be given together.")
    if has_u and has_t:
        return " AND user_id = ? AND tenant_id = ?", (str(expected_user_id).strip(), str(expected_tenant_id).strip())
    if required_in_server_mode and os.environ.get("APP_EXECUTION_MODE", "").strip().lower() == "server":
        raise JobOwnershipError("This job operation requires the acting user_id and tenant_id in server mode.")
    return "", ()


class DurableJobStore:
    """Thread-safe, user-isolated SQLite WAL durable background job ledger & artifact store."""

    def __init__(
        self,
        *,
        db_path: Optional[Path] = None,
        artifacts_root: Optional[Path] = None,
    ) -> None:
        base_storage = Path(__file__).resolve().parents[1] / "storage"
        self.db_path = Path(db_path) if db_path is not None else (base_storage / "durable_jobs.db")
        self.artifacts_root = Path(artifacts_root) if artifacts_root is not None else (self.db_path.parent / "durable_jobs")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.artifacts_root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=10000;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS background_jobs (
                    id                      TEXT PRIMARY KEY,
                    user_id                 TEXT NOT NULL,
                    tenant_id               TEXT NOT NULL,
                    module                  TEXT NOT NULL DEFAULT 'translator',
                    job_type                TEXT NOT NULL DEFAULT 'document_translation',
                    client_request_id       TEXT NOT NULL DEFAULT '',
                    original_filename       TEXT NOT NULL DEFAULT '',
                    status                  TEXT NOT NULL DEFAULT 'QUEUED',
                    progress_percent        REAL NOT NULL DEFAULT 0.0,
                    completed_units         INTEGER NOT NULL DEFAULT 0,
                    total_units             INTEGER NOT NULL DEFAULT 0,
                    current_stage_label     TEXT NOT NULL DEFAULT 'Queued',
                    eta_seconds             REAL,
                    input_payload_path      TEXT NOT NULL DEFAULT '',
                    checkpoint_json         TEXT NOT NULL DEFAULT '{}',
                    partial_output_path     TEXT NOT NULL DEFAULT '',
                    final_output_path       TEXT NOT NULL DEFAULT '',
                    final_output_filename   TEXT NOT NULL DEFAULT '',
                    final_output_mime       TEXT NOT NULL DEFAULT '',
                    error_details           TEXT NOT NULL DEFAULT '',
                    created_at              TEXT NOT NULL,
                    started_at              TEXT NOT NULL DEFAULT '',
                    updated_at              TEXT NOT NULL,
                    completed_at            TEXT NOT NULL DEFAULT '',
                    last_viewed_by_user_at  TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS idx_bg_jobs_user_status
                    ON background_jobs (user_id, tenant_id, updated_at DESC);
                CREATE UNIQUE INDEX IF NOT EXISTS idx_bg_jobs_idempotency
                    ON background_jobs (user_id, client_request_id)
                    WHERE client_request_id != '';

                CREATE TABLE IF NOT EXISTS background_job_events (
                    seq_id       INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id       TEXT NOT NULL REFERENCES background_jobs(id) ON DELETE CASCADE,
                    user_id      TEXT NOT NULL,
                    event_type   TEXT NOT NULL,
                    message      TEXT NOT NULL DEFAULT '',
                    payload_json TEXT NOT NULL DEFAULT '{}',
                    created_at   TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_bg_events_job_seq
                    ON background_job_events (job_id, seq_id ASC);
                """
            )
            # Additive schema migrations for Guided Outcome Journey & Failure Recovery
            existing_cols = {
                str(r[1]) for r in conn.execute("PRAGMA table_info(background_jobs);").fetchall()
            }
            migrations = (
                ("journey_step", "INTEGER NOT NULL DEFAULT 1"),
                ("failure_checkpoint_json", "TEXT NOT NULL DEFAULT '{}'"),
                ("review_signoff_json", "TEXT NOT NULL DEFAULT '{}'"),
                ("outcome_artifacts_json", "TEXT NOT NULL DEFAULT '{}'"),
                ("closed_at", "TEXT NOT NULL DEFAULT ''"),
                ("master_pdf_path", "TEXT NOT NULL DEFAULT ''"),
                ("slice_pdf_path", "TEXT NOT NULL DEFAULT ''"),
                ("remainder_pdf_path", "TEXT NOT NULL DEFAULT ''"),
                ("selected_pages_json", "TEXT NOT NULL DEFAULT '[]'"),
                ("page_number_map_json", "TEXT NOT NULL DEFAULT '{}'"),
                ("slice_mode", "TEXT NOT NULL DEFAULT 'full'"),
            )
            for col_name, col_def in migrations:
                if col_name not in existing_cols:
                    conn.execute(f"ALTER TABLE background_jobs ADD COLUMN {col_name} {col_def};")

    def _job_artifact_dir(self, tenant_id: str, user_id: str, job_id: str) -> Path:
        target = (
            self.artifacts_root
            / _safe_seg(tenant_id, "tenant")
            / _safe_seg(user_id, "user")
            / _safe_seg(job_id, "job")
        ).resolve()
        root_res = self.artifacts_root.resolve()
        if root_res not in target.parents and target != root_res:
            raise ValueError("Invalid artifact path.")
        target.mkdir(parents=True, exist_ok=True)
        return target

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        d = rebase_stored_paths(dict(row))
        for jcol, out_key in (
            ("checkpoint_json", "checkpoint_data"),
            ("failure_checkpoint_json", "failure_checkpoint"),
            ("review_signoff_json", "review_signoff"),
            ("outcome_artifacts_json", "outcome_artifacts"),
            ("page_number_map_json", "page_number_map"),
        ):
            try:
                d[out_key] = json.loads(d.get(jcol) or "{}")
            except Exception:
                d[out_key] = {}
        try:
            d["selected_pages"] = json.loads(d.get("selected_pages_json") or "[]")
        except Exception:
            d["selected_pages"] = []
        st = str(d.get("status") or "QUEUED").upper()
        d["journey_step"] = int(d.get("journey_step") or JOURNEY_STEP_FOR_STATUS.get(st, 1))
        return d

    def record_split_metadata(
        self,
        job_id: str,
        *,
        master_pdf_path: str = "",
        slice_pdf_path: str = "",
        remainder_pdf_path: str = "",
        selected_pages: Optional[List[int]] = None,
        page_number_map: Optional[Dict[Any, Any]] = None,
        slice_mode: str = "full",
    ) -> None:
        """Persists Smart PDF Split master/slice/remainder paths and page_number_map atomically."""
        now = _iso_now()
        sel_json = json.dumps([int(p) for p in (selected_pages or [])])
        map_json = json.dumps({str(k): int(v) for k, v in (page_number_map or {}).items()})
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE background_jobs
                SET master_pdf_path = ?,
                    slice_pdf_path = ?,
                    remainder_pdf_path = ?,
                    selected_pages_json = ?,
                    page_number_map_json = ?,
                    slice_mode = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    str(master_pdf_path or ""),
                    str(slice_pdf_path or ""),
                    str(remainder_pdf_path or ""),
                    sel_json,
                    map_json,
                    str(slice_mode or "full"),
                    now,
                    str(job_id),
                ),
            )

    def create_or_get_job(
        self,
        *,
        user_id: str,
        tenant_id: str,
        module: str = "translator",
        job_type: str = "document_translation",
        original_filename: str = "document.pdf",
        job_id: Optional[str] = None,
        client_request_id: str = "",
        total_units: int = 0,
        input_bytes: Optional[bytes] = None,
        checkpoint_data: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, Any], bool]:
        """
        Creates a durable `QUEUED` job row (and persists input bytes if provided).
        If `client_request_id` already exists for `user_id`, returns `(existing_job, False)`
        (idempotent duplicate-submission guard!).
        """
        clean_uid = str(user_id or "").strip()
        clean_tid = str(tenant_id or "").strip()
        if not clean_uid or not clean_tid:
            raise ValueError("Both user_id and tenant_id are required.")
        clean_req = str(client_request_id or "").strip()

        with self._lock, self._connect() as conn:
            if clean_req:
                existing = conn.execute(
                    "SELECT * FROM background_jobs WHERE user_id = ? AND client_request_id = ?",
                    (clean_uid, clean_req),
                ).fetchone()
                if existing is not None:
                    return self._row_to_dict(existing), False

            jid = str(job_id or f"bg_{uuid.uuid4().hex[:12]}").strip()
            now = _iso_now()
            existing_by_id = conn.execute(
                "SELECT * FROM background_jobs WHERE id = ?",
                (jid,),
            ).fetchone()
            if existing_by_id is not None:
                if (
                    str(existing_by_id["user_id"] or "") != clean_uid
                    or str(existing_by_id["tenant_id"] or "") != clean_tid
                ):
                    # Never return, resume, or overwrite a job that belongs to someone else.
                    raise JobOwnershipError("job_id already exists and belongs to a different owner.")
                ex_status = str(existing_by_id["status"] or "").upper()
                # RESUMING is not guarded: recovery actions set it just before asking for a worker,
                # so treating it as already running left every retried job without one.
                # A second request finds the job QUEUED or RUNNING and is still ignored.
                if ex_status in ("RUNNING", "QUEUED"):
                    return self._row_to_dict(existing_by_id), False
                try:
                    prev_ckpt = json.loads(existing_by_id["checkpoint_json"] or "{}")
                except Exception:
                    prev_ckpt = {}
                merged_ckpt = {**prev_ckpt, **(checkpoint_data or {})}
                input_path_str = str(existing_by_id["input_payload_path"] or "")
                if input_bytes and (not input_path_str or not Path(input_path_str).is_file()):
                    ext = Path(original_filename or "input.bin").suffix.lower() or ".bin"
                    jdir = self._job_artifact_dir(clean_tid, clean_uid, jid)
                    in_p = jdir / f"input_payload{ext}"
                    _atomic_write_bytes(in_p, input_bytes)
                    input_path_str = str(in_p)
                eff_tot = max(int(existing_by_id["total_units"] or 0), max(0, int(total_units)))
                conn.execute(
                    """
                    UPDATE background_jobs
                       SET status = 'QUEUED',
                           total_units = ?,
                           current_stage_label = 'Resuming from checkpoint...',
                           input_payload_path = ?,
                           checkpoint_json = ?,
                           error_details = '',
                           completed_at = '',
                           updated_at = ?
                     WHERE id = ?
                    """,
                    (
                        eff_tot,
                        input_path_str,
                        json.dumps(merged_ckpt, ensure_ascii=False, default=str),
                        now,
                        jid,
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO background_job_events (job_id, user_id, event_type, message, payload_json, created_at)
                    VALUES (?, ?, 'status', 'Job resumed in-place from checkpoint', '{"status":"QUEUED","resumed_in_place":true}', ?)
                    """,
                    (jid, clean_uid, now),
                )
                resumed_row = conn.execute("SELECT * FROM background_jobs WHERE id = ?", (jid,)).fetchone()
                assert resumed_row is not None
                return self._row_to_dict(resumed_row), True

            input_path_str = ""
            if input_bytes:
                ext = Path(original_filename or "input.bin").suffix.lower() or ".bin"
                jdir = self._job_artifact_dir(clean_tid, clean_uid, jid)
                in_p = jdir / f"input_payload{ext}"
                _atomic_write_bytes(in_p, input_bytes)
                input_path_str = str(in_p)

            ckpt_str = json.dumps(checkpoint_data or {}, ensure_ascii=False, default=str)
            conn.execute(
                """
                INSERT INTO background_jobs (
                    id, user_id, tenant_id, module, job_type, client_request_id,
                    original_filename, status, progress_percent, completed_units,
                    total_units, current_stage_label, input_payload_path,
                    checkpoint_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'QUEUED', 0.0, 0, ?, 'Queued', ?, ?, ?, ?)
                """,
                (
                    jid, clean_uid, clean_tid, str(module or "translator"),
                    str(job_type or "document_translation"), clean_req,
                    str(original_filename or ""), max(0, int(total_units)),
                    input_path_str, ckpt_str, now, now,
                ),
            )
            conn.execute(
                """
                INSERT INTO background_job_events (job_id, user_id, event_type, message, payload_json, created_at)
                VALUES (?, ?, 'status', 'Job queued on server', '{"status":"QUEUED"}', ?)
                """,
                (jid, clean_uid, now),
            )
            row = conn.execute("SELECT * FROM background_jobs WHERE id = ?", (jid,)).fetchone()
            assert row is not None
            return self._row_to_dict(row), True

    def update_job_progress(
        self,
        job_id: str,
        *,
        status: Optional[str] = None,
        progress_percent: Optional[float] = None,
        completed_units: Optional[int] = None,
        total_units: Optional[int] = None,
        current_stage_label: Optional[str] = None,
        eta_seconds: Optional[float] = None,
        checkpoint_data: Optional[Dict[str, Any]] = None,
        failure_checkpoint: Optional[Dict[str, Any]] = None,
        error_details: Optional[str] = None,
        event_type: Optional[str] = None,
        event_message: Optional[str] = None,
        event_payload: Optional[Dict[str, Any]] = None,
        expected_user_id: Optional[str] = None,
        expected_tenant_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Atomically updates job progress, checkpoint, and optionally appends an ordered event.

        Pass `expected_user_id`/`expected_tenant_id` from any user-triggered path; internal workers that
        already hold a verified job context may omit them."""
        now = _iso_now()
        scope_sql, scope_params = _owner_scope(expected_user_id, expected_tenant_id)
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM background_jobs WHERE id = ?" + scope_sql, (job_id, *scope_params)).fetchone()
            if row is None:
                return None
            cur = dict(row)
            new_status = str(status).upper() if status else cur["status"]
            started_at = cur["started_at"] or (now if new_status == "RUNNING" else "")
            completed_at = cur["completed_at"] or (now if new_status in ("COMPLETED", "FAILED", "STOPPED") else "")

            ckpt_json = cur["checkpoint_json"]
            if checkpoint_data is not None:
                try:
                    merged = {**json.loads(ckpt_json or "{}"), **checkpoint_data}
                except Exception:
                    merged = dict(checkpoint_data)
                ckpt_json = json.dumps(merged, ensure_ascii=False, default=str)
                # Mirror checkpoint atomically to disk
                try:
                    jdir = self._job_artifact_dir(cur["tenant_id"], cur["user_id"], job_id)
                    _atomic_write_bytes(jdir / "checkpoint.json", ckpt_json.encode("utf-8"))
                except Exception:
                    pass

            fc_json = cur.get("failure_checkpoint_json", "{}")
            if failure_checkpoint is not None:
                fc_json = json.dumps(failure_checkpoint, ensure_ascii=False, default=str)

            conn.execute(
                """
                UPDATE background_jobs
                SET status = ?,
                    progress_percent = ?,
                    completed_units = ?,
                    total_units = ?,
                    current_stage_label = ?,
                    eta_seconds = ?,
                    checkpoint_json = ?,
                    failure_checkpoint_json = ?,
                    error_details = ?,
                    started_at = ?,
                    updated_at = ?,
                    completed_at = ?
                WHERE id = ?
                """,
                (
                    new_status,
                    round(max(0.0, min(100.0, float(progress_percent))) if progress_percent is not None else float(cur["progress_percent"]), 2),
                    int(completed_units) if completed_units is not None else int(cur["completed_units"]),
                    int(total_units) if total_units is not None else int(cur["total_units"]),
                    str(current_stage_label) if current_stage_label is not None else cur["current_stage_label"],
                    eta_seconds if eta_seconds is not None else cur["eta_seconds"],
                    ckpt_json,
                    fc_json,
                    str(error_details) if error_details is not None else cur["error_details"],
                    started_at,
                    now,
                    completed_at,
                    job_id,
                ),
            )
            if event_type:
                conn.execute(
                    """
                    INSERT INTO background_job_events (job_id, user_id, event_type, message, payload_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        job_id,
                        cur["user_id"],
                        str(event_type),
                        str(event_message or ""),
                        json.dumps(event_payload or {}, ensure_ascii=False, default=str),
                        now,
                    ),
                )
            updated = conn.execute("SELECT * FROM background_jobs WHERE id = ?", (job_id,)).fetchone()
            return self._row_to_dict(updated) if updated else None

    def save_final_artifact(
        self,
        job_id: str,
        *,
        data: bytes,
        filename: str,
        mime: str = "application/pdf",
        expected_user_id: Optional[str] = None,
        expected_tenant_id: Optional[str] = None,
    ) -> Optional[str]:
        """Persists the final deliverable artifact to durable disk and links it in `background_jobs`."""
        scope_sql, scope_params = _owner_scope(expected_user_id, expected_tenant_id)
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT tenant_id, user_id FROM background_jobs WHERE id = ?" + scope_sql, (job_id, *scope_params)
            ).fetchone()
            if row is None:
                return None
            jdir = self._job_artifact_dir(row["tenant_id"], row["user_id"], job_id)
            safe_name = _safe_seg(Path(filename).stem, "output") + (Path(filename).suffix.lower() or ".pdf")
            out_path = jdir / safe_name
            _atomic_write_bytes(out_path, data)
            conn.execute(
                """
                UPDATE background_jobs
                SET final_output_path = ?, final_output_filename = ?, final_output_mime = ?, updated_at = ?
                WHERE id = ?
                """,
                (str(out_path), filename, mime, _iso_now(), job_id),
            )
            return str(out_path)

    def get_job(self, *, user_id: str, tenant_id: str, job_id: str) -> Optional[Dict[str, Any]]:
        """Strict user + tenant isolated job lookup."""
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM background_jobs WHERE id = ? AND user_id = ? AND tenant_id = ?",
                (job_id, str(user_id).strip(), str(tenant_id).strip()),
            ).fetchone()
            return self._row_to_dict(row) if row else None

    def list_jobs_for_user(
        self,
        *,
        user_id: str,
        tenant_id: str,
        limit: int = 80,
    ) -> List[Dict[str, Any]]:
        """Lists durable jobs owned by `(user_id, tenant_id)` ordered newest-first."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM background_jobs
                WHERE user_id = ? AND tenant_id = ?
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (str(user_id).strip(), str(tenant_id).strip(), max(1, int(limit))),
            ).fetchall()
            return [self._row_to_dict(r) for r in rows]

    def get_active_and_recent_jobs(
        self,
        *,
        user_id: str,
        tenant_id: str,
        limit: int = 15,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        Authoritative login-bootstrap snapshot for `user_id`:
          - `active_jobs`: QUEUED, RUNNING, PAUSING, PAUSED, STOPPING
          - `completed_unviewed`: COMPLETED jobs finished after `last_viewed_by_user_at`
          - `resumable_jobs`: PAUSED, FAILED, or STOPPED jobs with saved input/checkpoint
          - `recent_jobs`: latest N jobs newest-first
        """
        clean_uid = str(user_id or "").strip()
        clean_tid = str(tenant_id or "").strip()
        if not clean_uid or not clean_tid:
            return {"active_jobs": [], "completed_unviewed": [], "resumable_jobs": [], "recent_jobs": []}
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM background_jobs
                WHERE user_id = ? AND tenant_id = ?
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (clean_uid, clean_tid, max(1, int(limit))),
            ).fetchall()
        recent = [self._row_to_dict(r) for r in rows]
        active = [j for j in recent if j["status"] in ACTIVE_STATUSES]
        completed_unviewed = [
            j for j in recent
            if j["status"] == "COMPLETED"
            and (not j["last_viewed_by_user_at"] or j["completed_at"] > j["last_viewed_by_user_at"])
        ]
        resumable = [
            j for j in recent
            if j["status"] in RESUMABLE_STATUSES and bool(j.get("input_payload_path"))
        ]
        return {
            "active_jobs": active,
            "completed_unviewed": completed_unviewed,
            "resumable_jobs": resumable,
            "recent_jobs": recent,
        }

    def get_events_since(
        self,
        *,
        user_id: str,
        tenant_id: str,
        job_id: str,
        last_seq_id: int = 0,
        limit: int = 100,
    ) -> Dict[str, Any]:
        """Ordered, duplicate-free event replay strictly scoped to `(user_id, tenant_id, job_id)`."""
        job = self.get_job(user_id=user_id, tenant_id=tenant_id, job_id=job_id)
        if job is None:
            return {"events": [], "latest_seq_id": int(last_seq_id)}
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT seq_id, job_id, event_type, message, payload_json, created_at
                FROM background_job_events
                WHERE job_id = ? AND user_id = ? AND seq_id > ?
                ORDER BY seq_id ASC
                LIMIT ?
                """,
                (job_id, str(user_id).strip(), int(last_seq_id), max(1, int(limit))),
            ).fetchall()
        events = []
        latest_seq = int(last_seq_id)
        for r in rows:
            d = dict(r)
            try:
                d["payload"] = json.loads(d.pop("payload_json", "{}") or "{}")
            except Exception:
                d["payload"] = {}
            latest_seq = max(latest_seq, int(d["seq_id"]))
            events.append(d)
        return {"events": events, "latest_seq_id": latest_seq}

    def mark_job_viewed(self, *, user_id: str, tenant_id: str, job_id: str) -> bool:
        """Marks a completed job as viewed by its owner so 'Completed While Away' clears."""
        now = _iso_now()
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE background_jobs
                SET last_viewed_by_user_at = ?
                WHERE id = ? AND user_id = ? AND tenant_id = ?
                """,
                (now, job_id, str(user_id).strip(), str(tenant_id).strip()),
            )
            return cur.rowcount > 0

    def read_final_artifact_bytes(
        self,
        *,
        user_id: str,
        tenant_id: str,
        job_id: str,
    ) -> Optional[Tuple[bytes, str, str]]:
        """Lazily reads persisted final artifact bytes strictly for the owning user."""
        job = self.get_job(user_id=user_id, tenant_id=tenant_id, job_id=job_id)
        if not job or not job.get("final_output_path"):
            return None
        p = Path(job["final_output_path"]).resolve()
        root_res = self.artifacts_root.resolve()
        if root_res not in p.parents or not p.is_file():
            return None
        return (
            p.read_bytes(),
            job.get("final_output_filename") or p.name,
            job.get("final_output_mime") or "application/octet-stream",
        )

    def self_heal_interrupted_jobs_on_boot(self) -> int:
        """
        On server boot, transitions any stale QUEUED/RUNNING/PAUSING/STOPPING jobs from
        an unexpected restart cleanly to PAUSED with prior progress & checkpoints intact.
        """
        now = _iso_now()
        with self._lock, self._connect() as conn:
            stale = conn.execute(
                "SELECT id, user_id, completed_units FROM background_jobs WHERE status IN ('QUEUED','RUNNING','PAUSING','STOPPING')"
            ).fetchall()
            for r in stale:
                msg = f"Paused (Server Restarted — {int(r['completed_units'])} unit(s) preserved; click Resume)"
                conn.execute(
                    """
                    UPDATE background_jobs
                    SET status = 'PAUSED', current_stage_label = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (msg, now, r["id"]),
                )
                conn.execute(
                    """
                    INSERT INTO background_job_events (job_id, user_id, event_type, message, payload_json, created_at)
                    VALUES (?, ?, 'status', ?, '{"status":"PAUSED","interrupted_on_boot":true}', ?)
                    """,
                    (r["id"], r["user_id"], msg, now),
                )
            return len(stale)

    def list_recent_job_events(self, *, limit: int = 100) -> List[Dict[str, Any]]:
        """Lists the most recent durable background job events across jobs (Admin Log Center)."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT seq_id, job_id, user_id, event_type, message, created_at
                FROM background_job_events
                ORDER BY seq_id DESC
                LIMIT ?
                """,
                (max(1, min(500, int(limit))),),
            ).fetchall()
        return [dict(r) for r in rows]

    def prune_completed_job_events(self) -> int:
        """Deletes event rows for finished jobs (COMPLETED/FAILED/STOPPED/CLOSED) while preserving active jobs."""
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                DELETE FROM background_job_events
                WHERE job_id IN (
                    SELECT id FROM background_jobs WHERE status IN ('COMPLETED', 'FAILED', 'STOPPED', 'CLOSED')
                )
                """
            )
            return int(cur.rowcount or 0)

    # ------------------------------------------------------------------
    # Guided 5-Step Outcome Journey & Failure Recovery Transitions
    # ------------------------------------------------------------------

    def record_action_required(
        self,
        job_id: str,
        *,
        failure_checkpoint: Dict[str, Any],
        error_details: str = "",
        expected_user_id: Optional[str] = None,
        expected_tenant_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Transitions a job to `ACTION_REQUIRED` (Paused at Error) with structured page/stage checkpoint."""
        scope_sql, scope_params = _owner_scope(expected_user_id, expected_tenant_id)
        now = _iso_now()
        fc_json = json.dumps(failure_checkpoint or {}, ensure_ascii=False, default=str)
        fp = int(failure_checkpoint.get("failed_page") or 1)
        tp = int(failure_checkpoint.get("total_pages") or fp)
        stage = str(failure_checkpoint.get("failed_stage") or "Translation")
        label = f"Action Required: Stopped at Page {fp} of {tp} ({stage})"
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT user_id FROM background_jobs WHERE id = ?" + scope_sql, (job_id, *scope_params)).fetchone()
            if row is None:
                return None
            conn.execute(
                """
                UPDATE background_jobs
                SET status = 'ACTION_REQUIRED',
                    journey_step = 2,
                    current_stage_label = ?,
                    failure_checkpoint_json = ?,
                    error_details = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (label, fc_json, str(error_details or failure_checkpoint.get("plain_reason") or ""), now, job_id),
            )
            conn.execute(
                """
                INSERT INTO background_job_events (job_id, user_id, event_type, message, payload_json, created_at)
                VALUES (?, ?, 'action_required', ?, ?, ?)
                """,
                (job_id, row["user_id"], label, fc_json, now),
            )
            updated = conn.execute("SELECT * FROM background_jobs WHERE id = ?", (job_id,)).fetchone()
            return self._row_to_dict(updated) if updated else None

    def transition_to_needs_review(
        self,
        job_id: str,
        *,
        partial_outcome: bool = False,
        checkpoint_data: Optional[Dict[str, Any]] = None,
        note: str = "",
        expected_user_id: Optional[str] = None,
        expected_tenant_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Advances a completed (or partial-closed) job cleanly into Step 3 (`NEEDS_REVIEW`)."""
        now = _iso_now()
        scope_sql, scope_params = _owner_scope(expected_user_id, expected_tenant_id)
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM background_jobs WHERE id = ?" + scope_sql, (job_id, *scope_params)).fetchone()
            if row is None:
                return None
            cur = dict(row)
            ckpt = {}
            try:
                ckpt = json.loads(cur.get("checkpoint_json") or "{}")
            except Exception:
                ckpt = {}
            if checkpoint_data:
                ckpt.update(checkpoint_data)
            if partial_outcome:
                ckpt["partial_outcome"] = True
            label = note or ("Partial Outcome Ready for Review" if partial_outcome else "Ready for Step 3: Review & Sign-Off")
            conn.execute(
                """
                UPDATE background_jobs
                SET status = 'NEEDS_REVIEW',
                    journey_step = 3,
                    progress_percent = CASE WHEN progress_percent < 100.0 AND ? = 0 THEN 100.0 ELSE progress_percent END,
                    current_stage_label = ?,
                    checkpoint_json = ?,
                    completed_at = CASE WHEN completed_at = '' THEN ? ELSE completed_at END,
                    updated_at = ?
                WHERE id = ?
                """,
                (1 if partial_outcome else 0, label, json.dumps(ckpt, ensure_ascii=False, default=str), now, now, job_id),
            )
            conn.execute(
                """
                INSERT INTO background_job_events (job_id, user_id, event_type, message, payload_json, created_at)
                VALUES (?, ?, 'journey', ?, ?, ?)
                """,
                (job_id, cur["user_id"], label, json.dumps({"status": "NEEDS_REVIEW", "partial_outcome": partial_outcome}), now),
            )
            updated = conn.execute("SELECT * FROM background_jobs WHERE id = ?", (job_id,)).fetchone()
            return self._row_to_dict(updated) if updated else None

    def approve_review_and_set_outcome(
        self,
        job_id: str,
        *,
        approved_by: str,
        skipped_ai_polish: bool = False,
        human_locked_count: int = 0,
        overflow_warning_count: int = 0,
        outcome_artifacts: Optional[Dict[str, Any]] = None,
        expected_user_id: Optional[str] = None,
        expected_tenant_id: Optional[str] = None,
        publish_gate_verdict: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Explicit Step 3 closure: locks review sign-off, stores final artifacts, advances to Step 4 (`OUTCOME_READY`).

        User-facing: in server mode `expected_user_id` + `expected_tenant_id` are mandatory.
        WP2 Export Blocking: refuses transition if `publish_gate_verdict` indicates any G1–G10 failure."""
        eff_verdict = publish_gate_verdict
        if eff_verdict is None and isinstance(outcome_artifacts, dict):
            cand_v = outcome_artifacts.get("publish_gate_verdict")
            if isinstance(cand_v, dict):
                eff_verdict = cand_v
        if isinstance(eff_verdict, dict) and not bool(eff_verdict.get("can_publish", True)):
            raise PublishGateBlockedError(eff_verdict)

        now = _iso_now()
        scope_sql, scope_params = _owner_scope(expected_user_id, expected_tenant_id, required_in_server_mode=True)
        signoff: Dict[str, Any] = {
            "approved_by": str(approved_by or "user"),
            "approved_at": now,
            "skipped_ai_polish": bool(skipped_ai_polish),
            "human_locked_count": int(human_locked_count),
            "overflow_warning_count": int(overflow_warning_count),
        }
        if isinstance(eff_verdict, dict):
            signoff["publish_gate_passed"] = True
            signoff["publish_gate_summaries"] = eff_verdict.get("gate_summaries") or []
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM background_jobs WHERE id = ?" + scope_sql, (job_id, *scope_params)).fetchone()
            if row is None:
                return None
            cur = dict(row)
            if _has_no_translated_page(cur):
                raise PublishGateBlockedError({"can_publish": False, "failing_gates": [], "banner_message": _NO_PAGE_MESSAGE})
            existing_arts = {}
            try:
                existing_arts = json.loads(cur.get("outcome_artifacts_json") or "{}")
            except Exception:
                existing_arts = {}
            merged_arts = {**existing_arts, **(outcome_artifacts or {})}
            label = "Final Outcome Ready (Step 4: Preview & Download)"
            conn.execute(
                """
                UPDATE background_jobs
                SET status = 'OUTCOME_READY',
                    journey_step = 4,
                    current_stage_label = ?,
                    review_signoff_json = ?,
                    outcome_artifacts_json = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    label,
                    json.dumps(signoff, ensure_ascii=False, default=str),
                    json.dumps(merged_arts, ensure_ascii=False, default=str),
                    now,
                    job_id,
                ),
            )
            conn.execute(
                """
                INSERT INTO background_job_events (job_id, user_id, event_type, message, payload_json, created_at)
                VALUES (?, ?, 'journey', ?, ?, ?)
                """,
                (job_id, cur["user_id"], label, json.dumps({"status": "OUTCOME_READY", **signoff}), now),
            )
            updated = conn.execute("SELECT * FROM background_jobs WHERE id = ?", (job_id,)).fetchone()
            return self._row_to_dict(updated) if updated else None

    def close_job(
        self,
        job_id: str,
        *,
        closed_by: str = "",
        expected_user_id: Optional[str] = None,
        expected_tenant_id: Optional[str] = None,
        publish_gate_verdict: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Explicit Step 4 -> Step 5 closure: transitions job to `CLOSED` (archived receipt, downloads stay available).

        User-facing: in server mode `expected_user_id` + `expected_tenant_id` are mandatory.
        Blocked if any G1–G10 gate failed."""
        if isinstance(publish_gate_verdict, dict) and not bool(publish_gate_verdict.get("can_publish", True)):
            raise PublishGateBlockedError(publish_gate_verdict)
        now = _iso_now()
        label = "Closed & Archived (Step 5)"
        scope_sql, scope_params = _owner_scope(expected_user_id, expected_tenant_id, required_in_server_mode=True)
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT user_id, outcome_artifacts_json FROM background_jobs WHERE id = ?" + scope_sql,
                (job_id, *scope_params),
            ).fetchone()
            if row is None:
                return None
            if publish_gate_verdict is None:
                try:
                    saved_arts = json.loads(row["outcome_artifacts_json"] or "{}")
                except Exception:
                    saved_arts = {}
                saved_v = saved_arts.get("publish_gate_verdict") if isinstance(saved_arts, dict) else None
                if isinstance(saved_v, dict) and not bool(saved_v.get("can_publish", True)):
                    raise PublishGateBlockedError(saved_v)
            conn.execute(
                """
                UPDATE background_jobs
                SET status = 'CLOSED',
                    journey_step = 5,
                    current_stage_label = ?,
                    closed_at = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (label, now, now, job_id),
            )
            conn.execute(
                """
                INSERT INTO background_job_events (job_id, user_id, event_type, message, payload_json, created_at)
                VALUES (?, ?, 'journey', ?, ?, ?)
                """,
                (job_id, row["user_id"], label, json.dumps({"status": "CLOSED", "closed_by": closed_by}), now),
            )
            updated = conn.execute("SELECT * FROM background_jobs WHERE id = ?", (job_id,)).fetchone()
            return self._row_to_dict(updated) if updated else None

    def reopen_job_for_edits(
        self,
        job_id: str,
        *,
        reopened_by: str = "",
        expected_user_id: Optional[str] = None,
        expected_tenant_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Reopens a `CLOSED` or `OUTCOME_READY` job back into Step 3 (`NEEDS_REVIEW`) for further edits.

        User-facing: in server mode `expected_user_id` + `expected_tenant_id` are mandatory."""
        now = _iso_now()
        label = "Reopened for Edits (Step 3: Review & Sign-Off)"
        scope_sql, scope_params = _owner_scope(expected_user_id, expected_tenant_id, required_in_server_mode=True)
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT user_id FROM background_jobs WHERE id = ?" + scope_sql, (job_id, *scope_params)).fetchone()
            if row is None:
                return None
            conn.execute(
                """
                UPDATE background_jobs
                SET status = 'NEEDS_REVIEW',
                    journey_step = 3,
                    current_stage_label = ?,
                    closed_at = '',
                    updated_at = ?
                WHERE id = ?
                """,
                (label, now, job_id),
            )
            conn.execute(
                """
                INSERT INTO background_job_events (job_id, user_id, event_type, message, payload_json, created_at)
                VALUES (?, ?, 'journey', ?, ?, ?)
                """,
                (job_id, row["user_id"], label, json.dumps({"status": "NEEDS_REVIEW", "reopened_by": reopened_by}), now),
            )
            updated = conn.execute("SELECT * FROM background_jobs WHERE id = ?", (job_id,)).fetchone()
            return self._row_to_dict(updated) if updated else None

    def get_recovery_and_ready_summary(self, *, user_id: str, tenant_id: str, limit: int = 20) -> Dict[str, List[Dict[str, Any]]]:
        """
        Returns grouped jobs for the persistent Cross-Tab Visual Job & Recovery Dock
        (strict tenant + user scope). Never drops active/resuming/paused/failed/ready jobs.
        """
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM background_jobs
                WHERE user_id = ? AND tenant_id = ?
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (str(user_id), str(tenant_id), max(1, min(100, int(limit)))),
            ).fetchall()
        active_running: List[Dict[str, Any]] = []
        needs_recovery: List[Dict[str, Any]] = []
        needs_review: List[Dict[str, Any]] = []
        outcome_ready: List[Dict[str, Any]] = []
        for r in rows:
            item = self._row_to_dict(r)
            st = str(item.get("status") or "").upper()
            stage_l = str(item.get("current_stage_label") or "").strip().lower()
            # Exclude superseded jobs that were already re-launched as a new live worker
            if st == "STOPPED" and stage_l.startswith("re-launched as live job"):
                continue
            if st in ("QUEUED", "RUNNING", "RESUMING", "PAUSING", "STOPPING"):
                active_running.append(item)
            elif st in RECOVERY_NEEDED_STATUSES or st in ("PAUSED", "STOPPED"):
                needs_recovery.append(item)
            elif st in REVIEW_READY_STATUSES:
                needs_review.append(item)
            elif st == "OUTCOME_READY":
                outcome_ready.append(item)
        return {
            "active_running": active_running,
            "needs_recovery": needs_recovery,
            "needs_review": needs_review,
            "outcome_ready": outcome_ready,
        }

    def force_stop_job(
        self,
        job_id: str,
        *,
        user_id: str,
        tenant_id: str,
        reason: str = "Stopped by user",
    ) -> Optional[Dict[str, Any]]:
        """
        Immediately marks a job `STOPPED` in SQLite WAL even if no live worker thread
        is attached in memory (eliminates stuck `RESUMING` / orphaned `RUNNING` jobs).
        """
        now = _iso_now()
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT id FROM background_jobs WHERE id = ? AND user_id = ? AND tenant_id = ?",
                (str(job_id), str(user_id), str(tenant_id)),
            ).fetchone()
            if row is None:
                return None
            conn.execute(
                """
                UPDATE background_jobs
                SET status = 'STOPPED',
                    current_stage_label = ?,
                    completed_at = CASE WHEN completed_at = '' THEN ? ELSE completed_at END,
                    updated_at = ?
                WHERE id = ? AND user_id = ? AND tenant_id = ?
                """,
                (str(reason), now, now, str(job_id), str(user_id), str(tenant_id)),
            )
            conn.execute(
                """
                INSERT INTO background_job_events (job_id, user_id, event_type, message, payload_json, created_at)
                VALUES (?, ?, 'status', ?, '{"status":"STOPPED","force_stopped":true}', ?)
                """,
                (str(job_id), str(user_id), str(reason), now),
            )
            updated = conn.execute("SELECT * FROM background_jobs WHERE id = ?", (str(job_id),)).fetchone()
            return self._row_to_dict(updated) if updated else None

    def force_pause_job(
        self,
        job_id: str,
        *,
        user_id: str,
        tenant_id: str,
        reason: str = "Paused by user",
    ) -> Optional[Dict[str, Any]]:
        """
        Immediately marks a job `PAUSED` in SQLite WAL even if no live worker thread
        is attached in memory (prevents dead Pause buttons on orphaned jobs).
        """
        now = _iso_now()
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT id FROM background_jobs WHERE id = ? AND user_id = ? AND tenant_id = ?",
                (str(job_id), str(user_id), str(tenant_id)),
            ).fetchone()
            if row is None:
                return None
            conn.execute(
                """
                UPDATE background_jobs
                SET status = 'PAUSED',
                    current_stage_label = ?,
                    updated_at = ?
                WHERE id = ? AND user_id = ? AND tenant_id = ?
                """,
                (str(reason), now, str(job_id), str(user_id), str(tenant_id)),
            )
            conn.execute(
                """
                INSERT INTO background_job_events (job_id, user_id, event_type, message, payload_json, created_at)
                VALUES (?, ?, 'status', ?, '{"status":"PAUSED","force_paused":true}', ?)
                """,
                (str(job_id), str(user_id), str(reason), now),
            )
            updated = conn.execute("SELECT * FROM background_jobs WHERE id = ?", (str(job_id),)).fetchone()
            return self._row_to_dict(updated) if updated else None

    def reconcile_orphaned_active_jobs(
        self,
        *,
        live_job_ids: Optional[Sequence[str]] = None,
        user_id: Optional[str] = None,
        tenant_id: Optional[str] = None,
        min_stale_seconds: float = 15.0,
    ) -> List[str]:
        """
        Detects durable jobs stuck in `RUNNING`, `RESUMING`, `QUEUED`, `PAUSING`, or `STOPPING`
        that have NO live worker thread in memory and have not updated for `min_stale_seconds`,
        and transitions them to `ACTION_REQUIRED` with a clear recovery checkpoint.
        """
        live_set = {str(j) for j in (live_job_ids or []) if str(j).strip()}
        now_dt = datetime.now(timezone.utc)
        now_iso = _iso_now()
        reconciled: List[str] = []

        clauses = ["status IN ('RUNNING', 'RESUMING', 'QUEUED', 'PAUSING', 'STOPPING')"]
        params: List[Any] = []
        if user_id:
            clauses.append("user_id = ?")
            params.append(str(user_id))
        if tenant_id:
            clauses.append("tenant_id = ?")
            params.append(str(tenant_id))

        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM background_jobs WHERE {' AND '.join(clauses)}",
                tuple(params),
            ).fetchall()
            for r in rows:
                d = self._row_to_dict(r)
                jid = str(d["id"])
                if jid in live_set:
                    continue
                if min_stale_seconds > 0:
                    try:
                        upd_raw = str(d.get("updated_at") or "").replace("Z", "+00:00")
                        upd_dt = datetime.fromisoformat(upd_raw)
                        if upd_dt.tzinfo is None:
                            upd_dt = upd_dt.replace(tzinfo=timezone.utc)
                        if (now_dt - upd_dt).total_seconds() < float(min_stale_seconds):
                            continue
                    except Exception:
                        pass
                done_u = int(d.get("completed_units") or 0)
                total_u = int(d.get("total_units") or 0)
                fp = done_u + 1
                fc = dict(d.get("failure_checkpoint") or {})
                fc.setdefault("failed_page", fp)
                fc.setdefault("total_pages", total_u if total_u > 0 else 0)
                fc.setdefault("failed_stage", str(d.get("current_stage_label") or d.get("status") or "Translation"))
                fc.setdefault("succeeded_pages", list(range(1, done_u + 1)))
                fc.setdefault("succeeded_count", done_u)
                fc["plain_reason"] = (
                    "No background worker is currently attached to this job "
                    "(likely interrupted by a server restart or stalled resume)."
                )
                fc["recommended_fix"] = (
                    "Click 'Retry From Failed Point' to spawn a fresh worker if the input file is cached, "
                    "or 'Stop & Clear' / 'Close With Partial Outcome' to move on."
                )
                fc["technical_detail"] = f"Orphaned {d.get('status')} job detected with 0 live threads."
                stage_msg = (
                    f"Worker detached at Page {fp}" + (f" of {total_u}" if total_u > 0 else "") + " — Action Required"
                )
                conn.execute(
                    """
                    UPDATE background_jobs
                    SET status = 'ACTION_REQUIRED',
                        current_stage_label = ?,
                        error_details = ?,
                        failure_checkpoint_json = ?,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (stage_msg, fc["plain_reason"], json.dumps(fc, ensure_ascii=False), now_iso, jid),
                )
                conn.execute(
                    """
                    INSERT INTO background_job_events (job_id, user_id, event_type, message, payload_json, created_at)
                    VALUES (?, ?, 'recovery', ?, '{"status":"ACTION_REQUIRED","orphaned":true}', ?)
                    """,
                    (jid, str(d["user_id"]), stage_msg, now_iso),
                )
                reconciled.append(jid)
        return reconciled

    def delete_job(self, job_id: str, *, user_id: str, tenant_id: str) -> bool:
        """Deletes a single durable job and its event history (strict user + tenant ownership)."""
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM background_jobs WHERE id = ? AND user_id = ? AND tenant_id = ?",
                (str(job_id), str(user_id), str(tenant_id)),
            )
            return int(cur.rowcount or 0) > 0

    def clear_jobs_for_user(
        self,
        *,
        user_id: str,
        tenant_id: str,
        include_active: bool = False,
    ) -> int:
        """Deletes durable job history for `(user_id, tenant_id)`."""
        with self._lock, self._connect() as conn:
            if include_active:
                cur = conn.execute(
                    "DELETE FROM background_jobs WHERE user_id = ? AND tenant_id = ?",
                    (str(user_id), str(tenant_id)),
                )
            else:
                cur = conn.execute(
                    """
                    DELETE FROM background_jobs
                    WHERE user_id = ? AND tenant_id = ?
                      AND status NOT IN ('QUEUED', 'RUNNING', 'PAUSING', 'STOPPING')
                    """,
                    (str(user_id), str(tenant_id)),
                )
            return int(cur.rowcount or 0)
