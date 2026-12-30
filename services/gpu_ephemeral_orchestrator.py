"""
services/gpu_ephemeral_orchestrator.py
--------------------------------------
Commit C: Ephemeral H100 80GB GPU Lifecycle Orchestrator, Small-Job CPU Bypass,
Streaming SSH/SCP Quarantined Handoff, Hard Stall/Wall-Clock Force-Destroy & 90s Rescue.

Key Guarantees:
  1. Small-Job CPU Bypass (`<= 2` pages):
     - Runs 1–2 page samples directly on Node 1 CPU + DO Serverless Inference with $0 GPU spend
       unless `force_gpu=True`.
  2. Clean Worker TM Isolation & Human-Lock Precedence:
     - Exports ONLY `is_human_locked = 1` entries to seed the worker's fresh `/tmp/.../worker_tm.db`.
     - Merges returned machine TM pairs into Node 1 with `is_human_locked = False` (never overwriting
       human-locked entries).
  3. Encrypted Streaming Pull Handoff (`shell=False` SSH, zero public `:8502`):
     - Streams remote artifacts in `64 KiB` chunks into quarantined staging with hard byte caps
       (`350 MB` deliverables, `50 MB` JSON), `O_NOFOLLOW` + `resolve_within` containment,
       SHA-256 verification against `handoff_manifest.json`, `looks_truncated()` validation,
       and atomic `os.replace()` promotion.
  4. Runaway Bill Prevention:
     - Hard wall-clock cap (`gpu_max_runtime_minutes`, default `180`) + no-progress stall timeout
       (`gpu_stall_timeout_minutes`, default `18`) trigger a `90s` bounded SCP checkpoint rescue,
       record a critical incident, and unconditionally run 4-check `destroy_droplet_verified()`.

100% pure-Python stdlib — zero PySide6, zero `ui/`, zero `streamlit` imports.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import sqlite3
import subprocess
import tarfile
import threading
import time
import uuid
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence, Tuple

from config.languages import SUPPORTED_LANGUAGES
from services.do_api_client import (
    DEFAULT_H100_SIZE_SLUG,
    DEFAULT_H100_SNAPSHOT_NAME,
    DEFAULT_NODE1_PUBLIC_IP,
    DigitalOceanAPIClient,
    extract_droplet_public_ipv4,
    resolve_fleet_ssh_key_ids,
)
from services.do_cloud_controller import DO_ALLOWED_REGIONS, get_node_role
from services.fleet_code_deployer import (
    DEFAULT_FLEET_SSH_KEY,
    build_remote_python_exec_arg,
    build_ssh_base_argv,
    deploy_worker_release_over_ssh,
    resolve_local_git_sha,
)
from services.runtime_incident_store import record_runtime_incident
from services.storage_manager import StorageManager, atomic_write_bytes, resolve_within, sanitize_stem
from services.tenant_context import TenantJobContext

if TYPE_CHECKING:
    from translation.batch_optimizer import TranslationMemoryCache

SMALL_JOB_CPU_BYPASS_MAX_PAGES = 2
MAX_MANIFEST_BYTES = 5 * 1024 * 1024
MAX_JSON_BUNDLE_BYTES = 50 * 1024 * 1024
MAX_DELIVERABLE_BYTES = 350 * 1024 * 1024
STREAM_CHUNK_BYTES = 65536
H100_HOURLY_USD_ESTIMATE = 4.41  # gpu-h100x1-80gb, December 2026
# The servers a book batch can be rented on: name -> (DigitalOcean size, US dollars an hour, on demand).
GPU_SERVERS = {
    "H100": (DEFAULT_H100_SIZE_SLUG, H100_HOURLY_USD_ESTIMATE),
    "H200": ("gpu-h200x1-141gb", 4.47),
}

_SAFE_LEAF_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,180}$")
_SAFE_JOB_DIR_RE = re.compile(r"^/tmp/klingua_job_[A-Za-z0-9_-]{4,80}$")


class EphemeralGpuStallOrTimeoutError(RuntimeError):
    """Raised when an ephemeral GPU run exceeds its wall-clock cap or no-progress stall ceiling."""


_WORKER_EXITED_MARK = "KLINGUA_WORKER_EXITED"
# Statuses of a run that may still have a server. The last one means its deletion failed.
OPEN_RUN_STATUSES = ("provisioning", "booting_ssh", "running", "handoff", "destroy_error_pending_watchdog")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_iso_utc(ts: str) -> Optional[datetime]:
    raw = (ts or "").strip()
    if not raw:
        return None
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def should_bypass_ephemeral_gpu(
    *,
    total_pages: int,
    force_gpu: bool = False,
    node_role: Optional[str] = None,
    ephemeral_gpu_enabled: Optional[bool] = None,
) -> Tuple[bool, str]:
    """
    Determines whether a translation job should run locally on Node 1 CPU instead of
    provisioning an ephemeral H100 droplet.
    """
    eff_role = get_node_role(node_role)
    if eff_role != "controller_studio_hub":
        return True, f"node_role_{eff_role or 'standalone'}_local_execution"

    if ephemeral_gpu_enabled is None:
        env_flag = os.environ.get("LOCALAI_EPHEMERAL_GPU_ENABLED", "true").strip().lower()
        enabled = env_flag in ("1", "true", "yes", "on")
    else:
        enabled = bool(ephemeral_gpu_enabled)

    if not enabled and not force_gpu:
        return True, "ephemeral_gpu_disabled"

    if not force_gpu and 0 < int(total_pages) <= SMALL_JOB_CPU_BYPASS_MAX_PAGES:
        return True, f"small_job_cpu_bypass_le_{SMALL_JOB_CPU_BYPASS_MAX_PAGES}_pages"

    return False, "ephemeral_h100_burst"


def missing_ephemeral_gpu_settings() -> List[str]:
    """Names of the settings an H100 burst cannot start without (empty list when all are set)."""
    missing: List[str] = []
    if not DEFAULT_H100_SNAPSHOT_NAME:
        missing.append("LOCALAI_H100_SNAPSHOT_NAME")
    if not resolve_fleet_ssh_key_ids():
        missing.append("LOCALAI_FLEET_SSH_KEY_IDS")
    return missing


def ephemeral_gpu_setup_problem(
    *,
    total_pages: int,
    has_do_token: Callable[[], bool],
    force_gpu: bool = False,
) -> str:
    """
    A user-facing message when this job would be sent to an H100 that cannot be provisioned, else "".
    Jobs that run locally (small job, GPU disabled, not the controller, no Node 1 id or DO token) are never blocked.
    """
    bypass, _ = should_bypass_ephemeral_gpu(total_pages=total_pages, force_gpu=force_gpu)
    if bypass or not os.environ.get("LOCALAI_NODE1_DROPLET_ID", "").strip().isdigit():
        return ""
    missing = missing_ephemeral_gpu_settings()
    if not missing or not has_do_token():
        return ""
    return (
        f"GPU setup is incomplete on this server (not set: {', '.join(missing)}). "
        "Ask your administrator to add these to /etc/localai/fleet.env and restart the app."
    )


def run_record_json(telemetry: Dict[str, Any], **facts: Any) -> str:
    """What a run spent its time on, small enough for one ledger column: facts plus the used stages."""
    kept = ("wall_seconds", "gpu_util_avg_pct", "gpu_idle_share_pct", "cpu_util_avg_pct", "vram_peak_mib")
    stages = {
        name: {k: st[k] for k in kept if k in st}
        for name, st in (telemetry.get("stages") or {}).items()
        if isinstance(st, dict) and st.get("wall_seconds")
    }
    overall = {k: v for k, v in (telemetry.get("overall_gpu") or {}).items() if k != "sample_count"}
    record = {**facts, "worker_seconds": telemetry.get("total_wall_seconds"), "overall": overall,
              "stages": stages, "counters": telemetry.get("counters") or {}}
    return json.dumps(record, ensure_ascii=False)


def average_gpu_util_pct(telemetry: Dict[str, Any]) -> float:
    """Average GPU use of a run, from the worker's `GpuStageProfiler.summary()` (or the older flat field)."""
    overall = telemetry.get("overall_gpu") or {}
    return float(overall.get("gpu_util_avg_pct") or telemetry.get("avg_gpu_util_pct") or 0.0)


class GpuFleetRunLedger:
    """
    SQLite WAL ledger (`storage/gpu_fleet_runs.db`) shared between `web_app.py` and the
    standalone `localai-gpu-watchdog.timer` daemon.
    """

    def __init__(self, db_path: Optional[Path] = None) -> None:
        default_root = Path(__file__).resolve().parents[1] / "storage"
        self.db_path = Path(db_path) if db_path is not None else (default_root / "gpu_fleet_runs.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()
        self._sync_wal_permissions()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=10000;")
        return conn

    def _sync_wal_permissions(self) -> None:
        """Ensures `.db`, `-wal`, and `-shm` files match parent directory ownership & `0644` mode."""
        with suppress(OSError):
            p_stat = self.db_path.parent.stat()
            for suffix in ("", "-wal", "-shm"):
                fp = Path(str(self.db_path) + suffix)
                if fp.exists():
                    with suppress(OSError):
                        os.chmod(fp, 0o644)
                    if hasattr(os, "chown") and os.geteuid() == 0:
                        with suppress(OSError):
                            os.chown(fp, p_stat.st_uid, p_stat.st_gid)

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS gpu_fleet_runs (
                    run_id                TEXT PRIMARY KEY,
                    job_id                TEXT NOT NULL,
                    tenant_id             TEXT NOT NULL,
                    droplet_id            TEXT NOT NULL DEFAULT '',
                    droplet_name          TEXT NOT NULL DEFAULT '',
                    public_ip             TEXT NOT NULL DEFAULT '',
                    snapshot_id           TEXT NOT NULL DEFAULT '',
                    git_sha               TEXT NOT NULL DEFAULT '',
                    status                TEXT NOT NULL DEFAULT 'provisioning',
                    created_at_utc        TEXT NOT NULL,
                    last_heartbeat_utc    TEXT NOT NULL,
                    max_runtime_minutes   INTEGER NOT NULL DEFAULT 180,
                    stall_timeout_minutes INTEGER NOT NULL DEFAULT 18,
                    completed_pages       INTEGER NOT NULL DEFAULT 0,
                    total_pages           INTEGER NOT NULL DEFAULT 0,
                    peak_gpu_util_pct     REAL NOT NULL DEFAULT 0.0,
                    peak_gpu_mem_mb       REAL NOT NULL DEFAULT 0.0,
                    avg_gpu_util_pct      REAL NOT NULL DEFAULT 0.0,
                    stage_timings_json    TEXT NOT NULL DEFAULT '{}',
                    estimated_cost_usd    REAL NOT NULL DEFAULT 0.0,
                    destroyed_at_utc      TEXT NOT NULL DEFAULT '',
                    incident_note         TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS idx_gpu_fleet_droplet ON gpu_fleet_runs(droplet_id);
                CREATE INDEX IF NOT EXISTS idx_gpu_fleet_status  ON gpu_fleet_runs(status);
                """
            )
            existing_cols = {
                str(r[1])
                for r in conn.execute("PRAGMA table_info(gpu_fleet_runs)").fetchall()
            }
            if "avg_gpu_util_pct" not in existing_cols:
                conn.execute("ALTER TABLE gpu_fleet_runs ADD COLUMN avg_gpu_util_pct REAL NOT NULL DEFAULT 0.0")
            if "stage_timings_json" not in existing_cols:
                conn.execute("ALTER TABLE gpu_fleet_runs ADD COLUMN stage_timings_json TEXT NOT NULL DEFAULT '{}'")

    def create_run(
        self,
        *,
        run_id: str,
        job_id: str,
        tenant_id: str,
        droplet_id: Any = "",
        droplet_name: str = "",
        snapshot_id: Any = "",
        git_sha: str = "",
        total_pages: int = 0,
        max_runtime_minutes: int = 180,
        stall_timeout_minutes: int = 18,
    ) -> None:
        now = _utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO gpu_fleet_runs (
                    run_id, job_id, tenant_id, droplet_id, droplet_name, snapshot_id, git_sha,
                    status, created_at_utc, last_heartbeat_utc, max_runtime_minutes,
                    stall_timeout_minutes, total_pages
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'provisioning', ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    job_id,
                    tenant_id,
                    str(droplet_id or ""),
                    droplet_name,
                    str(snapshot_id or ""),
                    git_sha,
                    now,
                    now,
                    max(10, int(max_runtime_minutes)),
                    max(5, int(stall_timeout_minutes)),
                    max(0, int(total_pages)),
                ),
            )
        self._sync_wal_permissions()

    def update_run(self, run_id: str, *, touch_heartbeat: bool = False, **fields: Any) -> None:
        allowed = {
            "droplet_id",
            "droplet_name",
            "public_ip",
            "status",
            "completed_pages",
            "total_pages",
            "peak_gpu_util_pct",
            "peak_gpu_mem_mb",
            "avg_gpu_util_pct",
            "stage_timings_json",
            "estimated_cost_usd",
            "destroyed_at_utc",
            "incident_note",
        }
        updates: Dict[str, Any] = {k: v for k, v in fields.items() if k in allowed}
        if touch_heartbeat:
            updates["last_heartbeat_utc"] = _utc_now_iso()
        if not updates:
            return
        cols = ", ".join(f"{k} = ?" for k in updates)
        vals = list(updates.values()) + [run_id]
        with self._lock, self._connect() as conn:
            conn.execute(f"UPDATE gpu_fleet_runs SET {cols} WHERE run_id = ?", vals)
        self._sync_wal_permissions()

    def get_run_by_droplet_id(self, droplet_id: Any) -> Optional[Dict[str, Any]]:
        clean_id = str(droplet_id or "").strip()
        if not clean_id:
            return None
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM gpu_fleet_runs WHERE droplet_id = ? ORDER BY created_at_utc DESC LIMIT 1",
                (clean_id,),
            ).fetchone()
        return dict(row) if row is not None else None

    def list_open_runs(self) -> List[Dict[str, Any]]:
        """Runs that the ledger still counts as having a server."""
        marks = ", ".join("?" for _ in OPEN_RUN_STATUSES)
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM gpu_fleet_runs WHERE status IN ({marks})", OPEN_RUN_STATUSES
            ).fetchall()
        return [dict(r) for r in rows]

    def list_recent_runs(self, limit: int = 25) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM gpu_fleet_runs ORDER BY created_at_utc DESC LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()
        return [dict(r) for r in rows]


def _validate_safe_leaf(filename: str) -> str:
    clean = (filename or "").strip()
    if (
        not clean
        or "/" in clean
        or "\\" in clean
        or "\x00" in clean
        or clean in (".", "..")
        or ".." in clean
        or not _SAFE_LEAF_RE.match(clean)
    ):
        raise ValueError(f"Rejected unsafe handoff filename: {filename!r}")
    return clean


def stream_pull_file_to_staging(
    *,
    stream_reader: Callable[[str], Any],
    remote_abs_path: str,
    staging_dir: Path,
    leaf_name: str,
    max_bytes: int,
    expected_sha256: str = "",
) -> Path:
    """
    Streams a single remote artifact in `64 KiB` chunks into `staging_dir / leaf_name`
    using `O_CREAT | O_EXCL | O_NOFOLLOW`, enforcing `max_bytes` while streaming and
    verifying `expected_sha256` before returning.
    """
    safe_leaf = _validate_safe_leaf(leaf_name)
    staging_dir.mkdir(parents=True, exist_ok=True)
    target_path = resolve_within(staging_dir, safe_leaf)
    if target_path.exists() or target_path.is_symlink():
        raise FileExistsError(f"Staging file already exists: {target_path}")

    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    fd = os.open(str(target_path), flags, 0o600)
    hasher = hashlib.sha256()
    total_written = 0
    try:
        with stream_reader(remote_abs_path) as src_stream:
            while True:
                chunk = src_stream.read(STREAM_CHUNK_BYTES)
                if not chunk:
                    break
                total_written += len(chunk)
                if total_written > max_bytes:
                    raise ValueError(
                        f"Remote artifact {safe_leaf!r} exceeded hard cap of {max_bytes} bytes (aborted at {total_written})."
                    )
                hasher.update(chunk)
                os.write(fd, chunk)
    except Exception:
        with suppress(OSError):
            os.close(fd)
        target_path.unlink(missing_ok=True)
        raise
    else:
        os.close(fd)

    actual_sha = hasher.hexdigest()
    if expected_sha256 and actual_sha.lower() != expected_sha256.strip().lower():
        target_path.unlink(missing_ok=True)
        raise ValueError(
            f"SHA-256 mismatch on {safe_leaf!r}: expected {expected_sha256}, got {actual_sha}"
        )
    return target_path


class _SshCatStream:
    """Context manager streaming a remote file over OpenSSH (`shell=False`) in binary mode."""

    def __init__(self, ssh_base: List[str], remote_path: str, timeout: float = 180.0) -> None:
        self._cmd = list(ssh_base) + ["cat", remote_path]
        self._timeout = timeout
        self._proc: Optional[subprocess.Popen[bytes]] = None

    def __enter__(self) -> Any:
        self._proc = subprocess.Popen(
            self._cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            shell=False,
        )
        assert self._proc.stdout is not None
        return self._proc.stdout

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._proc is None:
            return
        if exc_type is not None:
            self._proc.kill()
            self._proc.wait(timeout=5)
            return
        _, err = self._proc.communicate(timeout=self._timeout)
        if self._proc.returncode != 0:
            err_msg = (err or b"").decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"SSH stream pull failed (rc={self._proc.returncode}): {err_msg[-300:]}")


def pull_and_verify_worker_handoff(
    *,
    remote_job_dir: str,
    tenant_root: Path,
    job_temp_dir: Path,
    book_context: str,
    tenant_id: str,
    master_tm: Optional[TranslationMemoryCache],
    stream_reader_factory: Callable[[str], Any],
    job_telemetry_dest: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Pulls `handoff_manifest.json` and all worker outputs into a quarantined staging folder,
    enforces size caps, path containment, SHA-256 digests, and `looks_truncated()` validation,
    promotes deliverables + `*_editable.json` atomically via `os.replace()`, and merges
    machine TM pairs without overwriting `is_human_locked = 1` rows.
    """
    if not _SAFE_JOB_DIR_RE.match(remote_job_dir):
        raise ValueError(f"Invalid remote_job_dir: {remote_job_dir!r}")

    staging_dir = resolve_within(job_temp_dir, f".staging_{uuid.uuid4().hex[:12]}")
    staging_dir.mkdir(parents=True, exist_ok=True)
    clean_bctx = sanitize_stem(book_context, default="my_book")

    try:
        manifest_staged = stream_pull_file_to_staging(
            stream_reader=stream_reader_factory,
            remote_abs_path=f"{remote_job_dir}/out/handoff_manifest.json",
            staging_dir=staging_dir,
            leaf_name="handoff_manifest.json",
            max_bytes=MAX_MANIFEST_BYTES,
        )
        manifest = json.loads(manifest_staged.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), list):
            raise ValueError("Invalid handoff_manifest.json structure.")

        staged_by_name: Dict[str, Tuple[Path, Dict[str, Any]]] = {}
        for f_meta in manifest["files"]:
            if not isinstance(f_meta, dict):
                continue
            fname = _validate_safe_leaf(str(f_meta.get("filename") or ""))
            fkind = str(f_meta.get("kind") or "")
            fsha = str(f_meta.get("sha256") or "").strip()
            if not fsha or len(fsha) != 64:
                raise ValueError(f"Missing valid 64-hex SHA-256 for {fname!r} in handoff_manifest.json")
            cap = MAX_DELIVERABLE_BYTES if fkind == "deliverable" else MAX_JSON_BUNDLE_BYTES
            sp = stream_pull_file_to_staging(
                stream_reader=stream_reader_factory,
                remote_abs_path=f"{remote_job_dir}/out/{fname}",
                staging_dir=staging_dir,
                leaf_name=fname,
                max_bytes=cap,
                expected_sha256=fsha,
            )
            if int(f_meta.get("size_bytes") or -1) != sp.stat().st_size:
                raise ValueError(f"Byte-length mismatch on {fname!r}")
            staged_by_name[fname] = (sp, f_meta)

        # Validate every editable_json before promoting any file
        from translation.quality_checker import looks_truncated

        parsed_editables: Dict[str, Dict[str, Any]] = {}
        truncation_by_lang: Dict[str, List[int]] = {}
        for fname, (sp, f_meta) in staged_by_name.items():
            if f_meta.get("kind") == "editable_json":
                ed = json.loads(sp.read_text(encoding="utf-8"))
                pages = ed.get("pages")
                tgt = str(f_meta.get("target_lang") or ed.get("target_lang") or "")
                if not isinstance(pages, list) or not pages or tgt not in SUPPORTED_LANGUAGES:
                    raise ValueError(f"Editable bundle {fname!r} failed schema validation.")
                trunc_pgs: List[int] = []
                for pg in pages:
                    if not isinstance(pg, dict):
                        continue
                    pn = int(pg.get("page_number") or 0)
                    orig_t = str(pg.get("original_text") or "").strip()
                    tran_t = str(pg.get("translated_text") or "").strip()
                    if tran_t and looks_truncated(tran_t, orig_t or None):
                        trunc_pgs.append(pn)
                parsed_editables[tgt] = ed
                truncation_by_lang[tgt] = trunc_pgs

        # Promote deliverables and editable JSONs atomically via os.replace()
        promoted_languages: Dict[str, Dict[str, Any]] = {}
        for fname, (sp, f_meta) in staged_by_name.items():
            fkind = f_meta.get("kind")
            tgt = str(f_meta.get("target_lang") or "")
            if fkind in ("deliverable", "editable_json") and tgt in SUPPORTED_LANGUAGES:
                dest_dir = resolve_within(tenant_root, "books", clean_bctx, tgt)
                dest_dir.mkdir(parents=True, exist_ok=True)
                dest_path = resolve_within(dest_dir, fname)
                os.replace(sp, dest_path)
                lang_rec = promoted_languages.setdefault(tgt, {"target_lang": tgt})
                if fkind == "deliverable":
                    lang_rec["deliverable_path"] = str(dest_path)
                    lang_rec["deliverable_filename"] = fname
                    lang_rec["deliverable_meta"] = f_meta
                else:
                    lang_rec["editable_draft_path"] = str(dest_path)
                    lang_rec["editable_payload"] = parsed_editables[tgt]
                    lang_rec["truncated_pages"] = truncation_by_lang.get(tgt, [])

        # Merge machine TM pairs into Node 1 WITHOUT overwriting is_human_locked = 1 entries
        tm_merged_count = 0
        if master_tm is not None and "new_tm_pairs.json" in staged_by_name:
            tm_sp, _ = staged_by_name["new_tm_pairs.json"]
            tm_data = json.loads(tm_sp.read_text(encoding="utf-8"))
            pairs: List[Tuple[str, str]] = []
            for item in (tm_data.get("entries") or []):
                if isinstance(item, dict):
                    k = str(item.get("tm_key") or "").strip()
                    v = str(item.get("translated_text") or "").strip()
                    if k and v and not looks_truncated(v, None):
                        pairs.append((k, v))
            if pairs:
                master_tm.put_many(tenant_id, pairs, is_human_locked=False)
                tm_merged_count = len(pairs)

        gpu_telemetry: Dict[str, Any] = {}
        persisted_telemetry_path = ""
        if "gpu_stage_telemetry.json" in staged_by_name:
            t_sp, _ = staged_by_name["gpu_stage_telemetry.json"]
            raw_telem_bytes = t_sp.read_bytes()
            gpu_telemetry = json.loads(raw_telem_bytes.decode("utf-8"))
            telem_dst = Path(job_telemetry_dest) if job_telemetry_dest is not None else (job_temp_dir.parent / "gpu_stage_telemetry.json")
            with suppress(OSError):
                telem_dst.parent.mkdir(parents=True, exist_ok=True)
                atomic_write_bytes(telem_dst, raw_telem_bytes)
                persisted_telemetry_path = str(telem_dst)

        return {
            "ok": True,
            "manifest": manifest,
            "promoted_languages": promoted_languages,
            "tm_merged_count": tm_merged_count,
            "gpu_stage_telemetry": gpu_telemetry,
            "gpu_stage_telemetry_path": persisted_telemetry_path,
        }
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)


def rescue_worker_checkpoints_over_ssh(
    *,
    ssh_base: List[str],
    remote_job_dir: str,
    rescue_dest_dir: Path,
    timeout_seconds: float = 90.0,
) -> Dict[str, Any]:
    """
    Best-effort timeout-bounded (`<= 90s`) tar pull of remote `checkpoints/`, `progress.json`,
    and `worker.log` before force-destroying a stalled/timed-out ephemeral GPU droplet.
    """
    if not _SAFE_JOB_DIR_RE.match(remote_job_dir):
        return {"ok": False, "rescued_files": [], "error": "invalid_remote_job_dir"}

    rescue_dest_dir.mkdir(parents=True, exist_ok=True)
    remote_cmd = (
        f"cd {remote_job_dir} 2>/dev/null && "
        "tar -czf - checkpoints progress.json worker.log 2>/dev/null || true"
    )
    try:
        proc = subprocess.run(
            list(ssh_base) + [remote_cmd],
            capture_output=True,
            timeout=max(10.0, min(120.0, float(timeout_seconds))),
            shell=False,
        )
        raw = proc.stdout or b""
        if not raw or len(raw) > MAX_JSON_BUNDLE_BYTES:
            return {"ok": False, "rescued_files": [], "bytes": len(raw)}

        rescued: List[str] = []
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
            for member in tf.getmembers():
                m_name = member.name.lstrip("./")
                if not m_name or ".." in m_name.split("/") or member.issym() or member.islnk():
                    continue
                if not member.isfile():
                    continue
                dest = resolve_within(rescue_dest_dir, *m_name.split("/"))
                dest.parent.mkdir(parents=True, exist_ok=True)
                f_obj = tf.extractfile(member)
                if f_obj is not None:
                    data = f_obj.read(MAX_JSON_BUNDLE_BYTES)
                    atomic_write_bytes(dest, data)
                    rescued.append(m_name)
        return {"ok": bool(rescued), "rescued_files": rescued, "dest_dir": str(rescue_dest_dir)}
    except Exception as exc:
        return {"ok": False, "rescued_files": [], "error": f"{type(exc).__name__}: {exc}"}


def _candidate_regions(snapshot_regions: Sequence[Any]) -> List[str]:
    """Regions holding the snapshot that the fleet client accepts, with nyc2 (the home region) first."""
    usable = [str(r) for r in snapshot_regions if str(r) in DO_ALLOWED_REGIONS]
    if not usable:
        return [str(snapshot_regions[0])]
    return sorted(usable, key=lambda r: r != "nyc2")


def _is_size_unavailable(create_res: Dict[str, Any]) -> bool:
    return create_res.get("status") == 422 and "not available in this region" in str(create_res.get("error") or "").lower()


class EphemeralGpuLease:
    """
    Commit 3: Shared Multi-Book H100 Session Lease.
    Provisions ONE ephemeral H100 droplet from Golden Snapshot, deploys the latest headless
    worker release ONCE, allows sequential multi-book runs to execute & hand off back-to-back
    on the warm H100 (saving `(N-1) * ~2.5 min` of redundant droplet boots), and guarantees
    4-check `destroy_droplet_verified()` teardown in `__exit__`.
    """

    def __init__(
        self,
        *,
        ctx: TenantJobContext,
        storage_manager: StorageManager,
        repo_root: Path,
        api_token: str,
        node1_droplet_id: Any,
        fleet_ssh_key_path: str = DEFAULT_FLEET_SSH_KEY,
        fleet_ssh_key_ids: Optional[Sequence[Any]] = None,
        snapshot_name: str = DEFAULT_H100_SNAPSHOT_NAME,
        node1_ip: str = DEFAULT_NODE1_PUBLIC_IP,
        nyayaflow_droplet_id: Any = "",
        nyayaflow_server_host: str = "",
        total_pages_hint: int = 0,
        max_runtime_minutes: int = 180,
        stall_timeout_minutes: int = 18,
        progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
        ledger: Optional[GpuFleetRunLedger] = None,
        do_client: Optional[DigitalOceanAPIClient] = None,
        server: str = "H100",
    ) -> None:
        self.server = server
        self.size_slug, self.hourly_usd = GPU_SERVERS[server]
        self.ctx = ctx
        self.storage_manager = storage_manager
        self.repo_root = Path(repo_root)
        self.api_token = api_token
        self.node1_droplet_id = node1_droplet_id
        self.fleet_ssh_key_path = fleet_ssh_key_path
        # No hardcoded default: LOCALAI_FLEET_SSH_KEY_IDS (comma separated). Empty -> provisioning refuses.
        self.fleet_ssh_key_ids = resolve_fleet_ssh_key_ids(fleet_ssh_key_ids)
        self.snapshot_name = snapshot_name
        self.node1_ip = node1_ip
        self.nyayaflow_droplet_id = nyayaflow_droplet_id
        self.nyayaflow_server_host = nyayaflow_server_host
        self.total_pages_hint = int(total_pages_hint or 0)
        self.max_runtime_minutes = int(max_runtime_minutes)
        self.stall_timeout_minutes = int(stall_timeout_minutes)
        self.progress_cb = progress_cb
        self.cancel_check = cancel_check

        self.admin_actor = type(
            "FleetAdmin",
            (),
            {"user_id": ctx.user_id or "system", "username": "fleet", "role": "admin", "tenant_id": ctx.tenant_id},
        )()
        self.client = do_client or DigitalOceanAPIClient(api_token=api_token)
        self.run_ledger = ledger or GpuFleetRunLedger(db_path=storage_manager.base_dir / "gpu_fleet_runs.db")
        self.git_sha = resolve_local_git_sha(self.repo_root)
        self.run_id = f"grun_{uuid.uuid4().hex[:12]}"
        self.droplet_id = 0
        self.droplet_name = ""
        self.pub_ip = ""
        self.kh_file: Optional[Path] = None
        self.ssh_base: List[str] = []
        self.deploy_res: Dict[str, Any] = {}
        self.boot_ready_s = 0.0
        self.setup_seconds = 0.0
        self.t_burst0 = 0.0
        self.max_wall_s = max(300.0, float(self.max_runtime_minutes) * 60.0)
        self.peak_util = 0.0
        self.peak_mem = 0.0
        self.final_ledger_status = "destroyed"
        self.incident_note = ""
        self.books_completed = 0

    def __enter__(self) -> "EphemeralGpuLease":
        clean_job_short = re.sub(r"[^a-zA-Z0-9]", "", self.ctx.job_id)[-12:] or uuid.uuid4().hex[:8]
        self.droplet_name = f"klingua-ephemeral-gpu-{clean_job_short.lower()}"

        snap = self.client.resolve_snapshot_by_name(current_user=self.admin_actor, exact_name=self.snapshot_name)
        snap_id = str(snap["id"])
        snap_regions = list(snap.get("regions") or ["nyc2"])
        regions = _candidate_regions(snap_regions)
        target_region = regions[0]

        self.run_ledger.create_run(
            run_id=self.run_id,
            job_id=self.ctx.job_id,
            tenant_id=self.ctx.tenant_id,
            droplet_name=self.droplet_name,
            snapshot_id=snap_id,
            git_sha=self.git_sha,
            total_pages=self.total_pages_hint,
            max_runtime_minutes=self.max_runtime_minutes,
            stall_timeout_minutes=self.stall_timeout_minutes,
        )

        self.t_burst0 = time.monotonic()
        if self.progress_cb:
            self.progress_cb({
                "fraction": 0.02,
                "stage_num": 1,
                "completed_pages": 0,
                "total_pages": self.total_pages_hint,
                "message": f"Provisioning ephemeral {self.server} worker from snapshot {snap_id} ({target_region})...",
            })

        for idx, target_region in enumerate(regions):
            create_res = self.client.create_ephemeral_gpu_droplet(
                current_user=self.admin_actor,
                name=self.droplet_name,
                snapshot_id=snap_id,
                ssh_keys=list(self.fleet_ssh_key_ids),
                region=target_region,
                size_slug=self.size_slug,
            )
            # Only a clean "no capacity here" refusal is retried: nothing was created, so nothing can leak.
            if create_res.get("ok") or not _is_size_unavailable(create_res) or idx + 1 == len(regions):
                break
            if self.progress_cb:
                self.progress_cb({
                    "fraction": 0.02,
                    "stage_num": 1,
                    "completed_pages": 0,
                    "total_pages": self.total_pages_hint,
                    "message": f"No {self.server} free in {target_region}; trying {regions[idx + 1]}...",
                })
        if not create_res.get("ok"):
            self.run_ledger.update_run(self.run_id, status="failed_create", incident_note=str(create_res.get("error") or ""))
            raise RuntimeError(
                f"Failed to provision ephemeral {self.server} droplet (regions tried: {', '.join(regions[:idx + 1])}): {create_res}"
            )

        self.droplet_id = int(((create_res.get("data") or {}).get("droplet") or {}).get("id") or 0)
        if not self.droplet_id:
            self.run_ledger.update_run(self.run_id, status="failed_create", incident_note="missing_droplet_id")
            raise RuntimeError(f"DigitalOcean create response lacked droplet.id: {create_res}")

        self.run_ledger.update_run(self.run_id, droplet_id=str(self.droplet_id), touch_heartbeat=True)
        self.kh_file = Path(f"/tmp/klingua_kh_{self.droplet_id}")

        # Sent on every round of the two waiting loops, so the watchdog can tell within minutes that the app died.
        def _still_starting() -> None:
            self.run_ledger.update_run(self.run_id, touch_heartbeat=True)

        try:
            boot_deadline = time.monotonic() + 420.0
            while time.monotonic() < boot_deadline:
                if self.cancel_check and self.cancel_check():
                    self.final_ledger_status = "cancelled_destroyed"
                    raise RuntimeError("Job cancelled by user while H100 droplet was booting.")
                _still_starting()
                g_res = self.client.get_droplet(current_user=self.admin_actor, droplet_id=self.droplet_id)
                if g_res.get("ok"):
                    d_obj = (g_res.get("data") or {}).get("droplet") or {}
                    if d_obj.get("status") == "active":
                        self.pub_ip = extract_droplet_public_ipv4(d_obj)
                        if self.pub_ip:
                            break
                time.sleep(5.0)

            if not self.pub_ip:
                self.final_ledger_status = "failed_destroyed"
                raise RuntimeError(f"Timed out waiting for H100 droplet {self.droplet_id} active IP.")

            self.run_ledger.update_run(self.run_id, public_ip=self.pub_ip, status="booting_ssh", touch_heartbeat=True)
            self.ssh_base = build_ssh_base_argv(
                host=self.pub_ip,
                ssh_key_path=self.fleet_ssh_key_path,
                known_hosts_file=self.kh_file,
            )

            ssh_ready = False
            ssh_deadline = time.monotonic() + 240.0
            while time.monotonic() < ssh_deadline:
                if self.cancel_check and self.cancel_check():
                    self.final_ledger_status = "cancelled_destroyed"
                    raise RuntimeError("Job cancelled by user during SSH handshake.")
                _still_starting()
                with suppress(subprocess.TimeoutExpired):  # normal while the server is still booting
                    pr = subprocess.run(
                        self.ssh_base + ["echo READY"], capture_output=True, text=True, timeout=15, shell=False
                    )
                    if pr.returncode == 0 and "READY" in pr.stdout:
                        ssh_ready = True
                        break
                time.sleep(4.0)
            if not ssh_ready:
                self.final_ledger_status = "failed_destroyed"
                raise RuntimeError(f"SSH handshake timed out on ephemeral H100 {self.pub_ip}.")

            self.boot_ready_s = round(time.monotonic() - self.t_burst0, 2)
            if self.progress_cb:
                self.progress_cb({
                    "fraction": 0.04,
                    "stage_num": 1,
                    "completed_pages": 0,
                    "total_pages": self.total_pages_hint,
                    "message": f"H100 online ({self.boot_ready_s}s) — deploying headless release {self.git_sha}...",
                })

            self.deploy_res = deploy_worker_release_over_ssh(
                repo_root=self.repo_root,
                host=self.pub_ip,
                ssh_key_path=self.fleet_ssh_key_path,
                known_hosts_file=self.kh_file,
                role="ephemeral_gpu_worker",
                git_sha=self.git_sha,
            )
            self.setup_seconds = round(time.monotonic() - self.t_burst0, 2)
            self.run_ledger.update_run(self.run_id, status="running", touch_heartbeat=True)
            return self
        except Exception:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self.droplet_id == 0:
            return
        d_id = self.droplet_id
        self.droplet_id = 0  # idempotent guard
        if self.kh_file is not None:
            self.kh_file.unlink(missing_ok=True)
        wall_hours = max(0.0, (time.monotonic() - self.t_burst0) / 3600.0)
        est_usd = round(wall_hours * self.hourly_usd, 4)
        try:
            del_out = self.client.destroy_droplet_verified(
                current_user=self.admin_actor,
                droplet_id=d_id,
                node1_droplet_id=self.node1_droplet_id,
                node1_ip=self.node1_ip,
                nyayaflow_droplet_id=self.nyayaflow_droplet_id,
                nyayaflow_server_host=self.nyayaflow_server_host,
            )
            self.run_ledger.update_run(
                self.run_id,
                status=self.final_ledger_status,
                peak_gpu_util_pct=self.peak_util,
                peak_gpu_mem_mb=self.peak_mem,
                estimated_cost_usd=est_usd,
                destroyed_at_utc=_utc_now_iso(),
                incident_note=self.incident_note or f"HTTP {del_out.get('status')}",
            )
        except Exception as del_exc:
            record_runtime_incident(
                "gpu_ephemeral_orchestrator",
                "destroy_droplet_verified_finally",
                del_exc,
                severity="critical",
            )
            self.run_ledger.update_run(
                self.run_id,
                status="destroy_error_pending_watchdog",
                estimated_cost_usd=est_usd,
                incident_note=f"destroy_failed: {type(del_exc).__name__}: {del_exc}"[:300],
            )


def run_ephemeral_gpu_translation_job(
    *,
    file_bytes: bytes,
    original_filename: str,
    source_lang: str,
    target_langs: Sequence[str],
    domain_profile: str,
    book_context: str,
    ctx: TenantJobContext,
    storage_manager: StorageManager,
    repo_root: Path,
    api_token: str,
    node1_droplet_id: Any,
    fleet_ssh_key_path: str = DEFAULT_FLEET_SSH_KEY,
    fleet_ssh_key_ids: Optional[Sequence[Any]] = None,
    snapshot_name: str = DEFAULT_H100_SNAPSHOT_NAME,
    node1_ip: str = DEFAULT_NODE1_PUBLIC_IP,
    nyayaflow_droplet_id: Any = "",
    nyayaflow_server_host: str = "",
    speed_mode: str = "balanced",
    quality_mode: str = "balanced_1b",
    tone_profile: str = "natural_book",
    literary_polish_mode: str = "auto",
    preferred_output_format: str = "same_as_input",
    translate_images: bool = True,
    selected_model_id: str = "indictrans2_1b",
    page_number_map: Optional[Dict[int, int]] = None,
    total_pages_hint: int = 0,
    max_runtime_minutes: int = 180,
    stall_timeout_minutes: int = 18,
    poll_interval_seconds: float = 4.0,
    tuning_overrides: Optional[Dict[str, Any]] = None,
    progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    ledger: Optional[GpuFleetRunLedger] = None,
    do_client: Optional[DigitalOceanAPIClient] = None,
    existing_lease: Optional[EphemeralGpuLease] = None,
    approved_terms: Optional[Dict[str, Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """
    Full unattended Ephemeral H100 Burst (single-book or warm multi-book shared lease):
      1. When `existing_lease` is None, creates & destroys one H100 via `EphemeralGpuLease`.
      2. When `existing_lease` is provided, reuses the warm H100 + deployed release, cleans
         up `/tmp/klingua_job_<id>` after verified handoff, and leaves teardown to the caller.
    """
    def _execute_on_lease(lease: EphemeralGpuLease) -> Dict[str, Any]:
        run_id = lease.run_id
        run_ledger = lease.run_ledger
        ssh_base = lease.ssh_base
        droplet_id = lease.droplet_id
        pub_ip = lease.pub_ip
        deploy_res = lease.deploy_res
        boot_ready_s = lease.boot_ready_s
        t_burst0 = lease.t_burst0
        max_wall_s = lease.max_wall_s
        remote_job_dir = f"/tmp/klingua_job_{re.sub(r'[^A-Za-z0-9_-]', '_', ctx.job_id)[:48]}"

        # 4. Stage input document, job_spec.json, and human-locked TM seed into `/tmp/klingua_job_<id>/in/`
        from translation.batch_optimizer import TranslationMemoryCache
        from translation.book_glossary import load_term_variants

        tenant_root = storage_manager.get_tenant_root(ctx)
        tm_db_path = resolve_within(tenant_root, "cache", "translation_memory.db")
        master_tm = TranslationMemoryCache(db_path=tm_db_path)
        locked_seed = master_tm.export_human_locked_entries(ctx.tenant_id)

        ext = Path(original_filename or "document.pdf").suffix.lower() or ".pdf"
        input_leaf = f"source_input{ext}"
        spec_payload: Dict[str, Any] = {
            "job_id": ctx.job_id,
            "tenant_id": ctx.tenant_id,
            "user_id": ctx.user_id,
            "original_filename": original_filename,
            "input_filename": input_leaf,
            "source_lang": source_lang,
            "target_langs": list(target_langs),
            "domain_profile": domain_profile,
            "book_context": book_context,
            "speed_mode": speed_mode,
            "quality_mode": quality_mode,
            "tone_profile": tone_profile,
            "literary_polish_mode": literary_polish_mode,
            "preferred_output_format": preferred_output_format,
            "translate_images": bool(translate_images),
            "selected_model_id": selected_model_id,
            "page_number_map": dict(page_number_map or {}),
            # Glossary of the book by language, as approved by its editors.
            "approved_terms": dict(approved_terms or {}),
        }
        # Optional preferred words: storage/tenants/<tenant>/glossaries/<file name stem>.json
        spec_payload["term_variants"] = load_term_variants(
            resolve_within(
                tenant_root, "glossaries", f"{sanitize_stem(Path(original_filename or 'document').stem)}.json"
            )
        )
        approved_glossary_by_lang: Dict[str, Dict[str, str]] = {}
        try:
            from services.terminology_store import TerminologyStore
            _t_store_orch = TerminologyStore(storage_manager.base_dir / "book_terminology.db")
            for _tl_g in target_langs:
                _g_rows = _t_store_orch.export_approved_glossary(
                    tenant_id=ctx.tenant_id,
                    book_context=book_context or sanitize_stem(Path(original_filename or "document").stem),
                    source_lang=source_lang,
                    target_lang=_tl_g,
                )
                if _g_rows:
                    approved_glossary_by_lang[str(_tl_g)] = _g_rows
        except Exception as _ag_exc:
            record_runtime_incident(
                "gpu_ephemeral_orchestrator",
                "load_approved_glossary_by_lang",
                _ag_exc,
                severity="debug",
            )

        spec_payload["approved_glossary_by_lang"] = approved_glossary_by_lang
        if tuning_overrides:
            spec_payload.update(tuning_overrides)

        stage_tar_buf = io.BytesIO()
        with tarfile.open(fileobj=stage_tar_buf, mode="w:gz") as tf:
            for name_i, raw_i in (
                (f"in/{input_leaf}", file_bytes),
                ("in/job_spec.json", json.dumps(spec_payload, ensure_ascii=False).encode("utf-8")),
                ("in/human_locked_tm_seed.json", json.dumps(locked_seed, ensure_ascii=False).encode("utf-8")),
            ):
                ti = tarfile.TarInfo(name=name_i)
                ti.size = len(raw_i)
                ti.mode = 0o600
                tf.addfile(ti, io.BytesIO(raw_i))

        stage_and_start_py = f"""
import io, os, subprocess, sys, tarfile
from pathlib import Path

jdir = Path({remote_job_dir!r})
jdir.mkdir(parents=True, exist_ok=True)
os.chmod(jdir, 0o700)
raw = sys.stdin.buffer.read()
with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
    tf.extractall(path=str(jdir))

log_f = open(jdir / "worker.log", "wb")
proc = subprocess.Popen(
    ["/opt/klingua-worker/shared/venv/bin/python", "/opt/klingua-worker/current/scripts/run_gpu_worker.py", "--job-dir", str(jdir)],
    stdin=subprocess.DEVNULL,
    stdout=log_f,
    stderr=subprocess.STDOUT,
    start_new_session=True,
    close_fds=True,
)
log_f.close()
(jdir / "worker.pid").write_text(str(proc.pid), encoding="utf-8")
print(proc.pid)
"""
        start_proc = subprocess.run(
            ssh_base + [build_remote_python_exec_arg(stage_and_start_py)],
            input=stage_tar_buf.getvalue(),
            capture_output=True,
            timeout=120,
            shell=False,
        )
        if start_proc.returncode != 0:
            lease.final_ledger_status = "failed_destroyed"
            err_s = (start_proc.stderr or start_proc.stdout or b"").decode("utf-8", errors="replace")
            raise RuntimeError(f"Failed to start remote GPU worker: {err_s[-400:]}")

        run_ledger.update_run(run_id, status="running", touch_heartbeat=True)

        # 5. Poll remote `progress.json` with shared wall-clock & per-book 18m stall ceilings
        max_stall_s = max(120.0, float(stall_timeout_minutes) * 60.0)
        last_sig: Tuple[Any, ...] = (-1, -1, -1.0, -1.0)
        last_advance_mono = time.monotonic()
        polls_without_worker = 0

        while True:
            now_m = time.monotonic()
            if cancel_check and cancel_check():
                with suppress(subprocess.TimeoutExpired):  # the server is destroyed next in any case
                    subprocess.run(ssh_base + [f"touch {remote_job_dir}/CANCEL"], capture_output=True, timeout=10, shell=False)
                lease.final_ledger_status = "cancelled_destroyed"
                raise RuntimeError("Job cancelled by user; stopping H100 worker and destroying droplet.")

            # Two polls in a row, because the worker may finish between the two halves of one poll.
            worker_exited = polls_without_worker >= 2
            if worker_exited or (now_m - t_burst0) > max_wall_s or (now_m - last_advance_mono) > max_stall_s:
                if worker_exited:
                    reason_kind = "worker_process_exited"
                elif (now_m - t_burst0) > max_wall_s:
                    reason_kind = f"max_runtime_exceeded_{max_runtime_minutes}m"
                else:
                    reason_kind = f"no_progress_stall_{stall_timeout_minutes}m"
                rescue_dir = resolve_within(
                    storage_manager.get_job_subdir("checkpoints", context=ctx),
                    f"rescued_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}",
                )
                rescue_res = rescue_worker_checkpoints_over_ssh(
                    ssh_base=ssh_base,
                    remote_job_dir=remote_job_dir,
                    rescue_dest_dir=rescue_dir,
                    timeout_seconds=90.0,
                )
                lease.incident_note = f"{reason_kind} (rescued={rescue_res.get('rescued_files')})"
                lease.final_ledger_status = "rescued_destroyed"
                err_obj = EphemeralGpuStallOrTimeoutError(
                    f"Ephemeral H100 force-destroy triggered due to {reason_kind}; "
                    f"checkpoint rescue={rescue_res.get('ok')}"
                )
                record_runtime_incident(
                    "gpu_ephemeral_orchestrator",
                    "run_ephemeral_gpu_translation_job",
                    err_obj,
                    severity="critical",
                )
                raise err_obj

            poll_cmd = (
                f"cat {remote_job_dir}/progress.json 2>/dev/null || echo '{{}}'; "
                f'kill -0 "$(cat {remote_job_dir}/worker.pid)" 2>/dev/null || printf "\\n{_WORKER_EXITED_MARK}\\n"'
            )
            try:
                p_res = subprocess.run(
                    ssh_base + [poll_cmd], capture_output=True, text=True, timeout=20, shell=False
                )
            except subprocess.TimeoutExpired:
                # One slow reply must not throw away a paid run; the stall limit above ends a lasting outage.
                time.sleep(max(1.5, float(poll_interval_seconds)))
                continue
            if p_res.returncode == 0 and p_res.stdout.strip():
                progress_json, exited_mark, _rest = p_res.stdout.partition(_WORKER_EXITED_MARK)
                polls_without_worker = polls_without_worker + 1 if exited_mark else 0
                try:
                    prog = json.loads(progress_json.strip())
                except Exception:
                    prog = {}
                if prog:
                    st_val = str(prog.get("status") or "running")
                    comp_p = int(prog.get("completed_pages") or 0)
                    tot_p = int(prog.get("total_pages") or total_pages_hint)
                    frac_p = float(prog.get("fraction") or 0.0)
                    stg_p = int(prog.get("stage_num") or 1)
                    hb_m = float(prog.get("heartbeat_monotonic") or 0.0)
                    lease.peak_util = max(lease.peak_util, float(prog.get("peak_gpu_util_pct") or prog.get("gpu_util_pct") or 0.0))
                    lease.peak_mem = max(lease.peak_mem, float(prog.get("peak_gpu_mem_mb") or prog.get("gpu_mem_used_mb") or 0.0))

                    sig = (stg_p, comp_p, round(frac_p, 3), round(hb_m, 1))
                    if sig != last_sig:
                        last_sig = sig
                        last_advance_mono = now_m
                        run_ledger.update_run(
                            run_id,
                            completed_pages=comp_p,
                            total_pages=tot_p,
                            peak_gpu_util_pct=lease.peak_util,
                            peak_gpu_mem_mb=lease.peak_mem,
                            touch_heartbeat=True,
                        )
                    if progress_cb:
                        progress_cb(prog)

                    if st_val == "completed":
                        break
                    if st_val == "failed":
                        lease.final_ledger_status = "failed_destroyed"
                        lease.incident_note = str(prog.get("error") or prog.get("message") or "worker_failed")[:300]
                        raise RuntimeError(f"H100 worker reported failure: {lease.incident_note}")

            time.sleep(max(1.5, float(poll_interval_seconds)))

        # 6. Encrypted streaming SSH pull handoff into quarantined staging -> atomic os.replace()
        t_handoff0 = time.monotonic()
        run_ledger.update_run(run_id, status="handoff", touch_heartbeat=True)
        if progress_cb:
            progress_cb({
                "fraction": 0.992,
                "stage_num": 5,
                "completed_pages": total_pages_hint,
                "total_pages": total_pages_hint,
                "message": "Pulling & verifying SHA-256 deliverables over encrypted SSH...",
            })

        job_temp_dir = storage_manager.get_job_subdir("temporary", context=ctx)
        handoff_res = pull_and_verify_worker_handoff(
            remote_job_dir=remote_job_dir,
            tenant_root=tenant_root,
            job_temp_dir=job_temp_dir,
            book_context=book_context,
            tenant_id=ctx.tenant_id,
            master_tm=master_tm,
            stream_reader_factory=lambda rpath: _SshCatStream(ssh_base, rpath),
        )
        # Clean up finished job dir on shared warm H100 so `/tmp` stays small across 20-book batches
        if existing_lease is not None:
            with suppress(OSError, subprocess.SubprocessError):
                subprocess.run(ssh_base + [f"rm -rf {remote_job_dir}"], capture_output=True, timeout=15, shell=False)

        lease.books_completed += 1
        handoff_res["deploy_telemetry"] = deploy_res
        handoff_res["boot_ready_seconds"] = boot_ready_s
        handoff_res["ephemeral_droplet_id"] = droplet_id
        handoff_res["ephemeral_public_ip"] = pub_ip
        handoff_res["peak_gpu_util_pct"] = lease.peak_util
        handoff_res["peak_gpu_mem_mb"] = lease.peak_mem
        _telem_obj = handoff_res.get("gpu_stage_telemetry") if isinstance(handoff_res.get("gpu_stage_telemetry"), dict) else {}
        _avg_gpu = average_gpu_util_pct(_telem_obj)
        lease.peak_mem = max(lease.peak_mem, float((_telem_obj.get("overall_gpu") or {}).get("vram_peak_mib") or 0.0))
        run_ledger.update_run(
            run_id,
            avg_gpu_util_pct=_avg_gpu,
            stage_timings_json=run_record_json(
                _telem_obj,
                target_langs=list(target_langs),
                model=selected_model_id,
                hourly_usd=lease.hourly_usd,
                boot_seconds=boot_ready_s,
                setup_seconds=lease.setup_seconds,
                handoff_seconds=round(time.monotonic() - t_handoff0, 2),
            ),
            peak_gpu_util_pct=lease.peak_util,
            peak_gpu_mem_mb=lease.peak_mem,
            touch_heartbeat=True,
        )
        return handoff_res

    if existing_lease is not None:
        return _execute_on_lease(existing_lease)

    with EphemeralGpuLease(
        ctx=ctx,
        storage_manager=storage_manager,
        repo_root=repo_root,
        api_token=api_token,
        node1_droplet_id=node1_droplet_id,
        fleet_ssh_key_path=fleet_ssh_key_path,
        fleet_ssh_key_ids=fleet_ssh_key_ids,
        snapshot_name=snapshot_name,
        node1_ip=node1_ip,
        nyayaflow_droplet_id=nyayaflow_droplet_id,
        nyayaflow_server_host=nyayaflow_server_host,
        total_pages_hint=total_pages_hint,
        max_runtime_minutes=max_runtime_minutes,
        stall_timeout_minutes=stall_timeout_minutes,
        progress_cb=progress_cb,
        cancel_check=cancel_check,
        ledger=ledger,
        do_client=do_client,
    ) as lease:
        return _execute_on_lease(lease)
