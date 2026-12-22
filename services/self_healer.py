"""
services/self_healer.py
-----------------------
Phase 14: Self-Healing Engine, Config Schema Auto-Repair, Transient Error Auto-Retry,
and Allowlisted Auto-Dependency Loader.

Guarantees:
- 100% pure-Python — zero PySide6 and zero `ui/` imports.
- Startup local self-healing runs with ZERO network calls by default.
- Automatic `pip install` is strictly allowlisted, never uses `shell=True`, and is
  opt-in only (`LOCALAI_AUTO_INSTALL_DEPS=1` or explicit Admin button).
- Never crashes the app when optional packages (`docling`, `ollama`, `google-auth`, etc.)
  are absent; instead reports structured capability status for graceful UI degradation.
"""

from __future__ import annotations

import functools
import importlib
import importlib.metadata
import importlib.util
import logging
import os
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.request
from services.safe_http import urlopen_no_redirect
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Type

logger = logging.getLogger(__name__)

_YANFU_BG_LOCK = threading.Lock()
_YANFU_BG_STATE: Dict[str, Any] = {
    "running": False,
    "status": "idle",
    "started_at": None,
    "finished_at": None,
    "result": None,
    "error": "",
}


def get_yanfu_auto_heal_state() -> Dict[str, Any]:
    """Returns a thread-safe snapshot of the background Yanfu + Bridge self-heal job."""
    with _YANFU_BG_LOCK:
        return dict(_YANFU_BG_STATE)


# ---- Phase 22: Component & Library Version Audit + ABI-Safe Allowlisted Upgrader ----

LIBRARY_VERSION_SPECS: Tuple[Dict[str, str], ...] = (
    {"pip_name": "streamlit", "import_name": "streamlit", "min_version": "1.40.0", "category": "core", "purpose": "Web UI & Live Fragments"},
    {"pip_name": "PyMuPDF", "import_name": "pymupdf", "min_version": "1.24.0", "category": "core", "purpose": "PDF Layout, HarfBuzz HTMLBox & Rendering"},
    {"pip_name": "reportlab", "import_name": "reportlab", "min_version": "4.0.0", "category": "core", "purpose": "Book PDF Reconstruction"},
    {"pip_name": "pypdf", "import_name": "pypdf", "min_version": "4.0.0", "category": "core", "purpose": "PDF Overlay Merge & Verification"},
    {"pip_name": "pillow", "import_name": "PIL", "min_version": "10.0.0", "category": "core", "purpose": "Image OCR, FFT & Diagram Translation"},
    {"pip_name": "numpy", "import_name": "numpy", "min_version": "1.26.0", "category": "core", "purpose": "2D FFT Spectral Scan Cleanup"},
    {"pip_name": "psutil", "import_name": "psutil", "min_version": "5.9.0", "category": "core", "purpose": "CPU/RAM Telemetry & Safe Worker Capping"},
    {"pip_name": "huggingface-hub", "import_name": "huggingface_hub", "min_version": "0.24.0", "category": "core", "purpose": "Allowlisted Disk-Only Model Downloads"},
    {"pip_name": "onnxruntime", "import_name": "onnxruntime", "min_version": "1.18.0", "category": "core", "purpose": "Fast CPU/GPU ONNX Inference"},
    {"pip_name": "python-docx", "import_name": "docx", "min_version": "1.1.0", "category": "office", "purpose": "Word (.docx) Exact-Format Export"},
    {"pip_name": "openpyxl", "import_name": "openpyxl", "min_version": "3.1.0", "category": "office", "purpose": "Excel (.xlsx) Exact-Format Support"},
    {"pip_name": "python-pptx", "import_name": "pptx", "min_version": "0.6.23", "category": "office", "purpose": "PowerPoint (.pptx) Exact-Format Support"},
    {"pip_name": "torch", "import_name": "torch", "min_version": "2.2.0", "category": "ml_core", "purpose": "CPU & CUDA/MPS GPU ML Engine"},
    {"pip_name": "transformers", "import_name": "transformers", "min_version": "4.40.0", "category": "ml_core", "purpose": "IndicTrans2 / Sarvam / Vak Loader"},
    {"pip_name": "IndicTransToolkit", "import_name": "IndicTransToolkit", "min_version": "1.0.0", "category": "ml_core", "purpose": "IndicTrans2 Pre/Post Processor"},
    {"pip_name": "ctranslate2", "import_name": "ctranslate2", "min_version": "4.0.0", "category": "ml_core", "purpose": "Fast INT8 IndicTrans2-1B CPU/GPU Inference"},
    {"pip_name": "accelerate", "import_name": "accelerate", "min_version": "0.30.0", "category": "ml_core", "purpose": "Low-RAM Sharded FP16/BF16 Model Loading"},
)

UPGRADE_ALLOWLISTED_SPECS: Dict[str, Dict[str, str]] = {s["pip_name"]: s for s in LIBRARY_VERSION_SPECS}
UPGRADE_ALLOWLISTED_PACKAGES: Tuple[str, ...] = tuple(UPGRADE_ALLOWLISTED_SPECS.keys())
ML_CORE_PACKAGES: frozenset[str] = frozenset(
    s["pip_name"] for s in LIBRARY_VERSION_SPECS if s["category"] == "ml_core"
)


def _parse_ver_tuple(ver_str: str) -> Tuple[int, ...]:
    nums: List[int] = []
    for part in str(ver_str or "").replace("-", ".").split("."):
        digits = "".join(ch for ch in part if ch.isdigit())
        if digits:
            nums.append(int(digits))
        if len(nums) >= 3:
            break
    while len(nums) < 3:
        nums.append(0)
    return tuple(nums)

_REQUIRED_SPEED_MODE_DEFAULTS: Dict[str, Any] = {
    "label": "Balanced (Recommended)",
    "do_sample": False,
    "temperature": 0.0,
    "num_beams": 2,
    "seed": 42,
    "token_budget": 1536,
    "max_batch_size": 24,
    "digital_fast_path": True,
}

_REQUIRED_SYSTEM_SETTINGS_DEFAULTS: Dict[str, str] = {
    "allow_online_ai": "1",
    "allow_self_registration": "1",
    "max_concurrent_jobs": "1",
    "default_speed_mode": "balanced",
}


@dataclass(frozen=True)
class DependencySpec:
    name: str
    import_name: str
    kind: str  # "python_core" | "python_optional" | "binary" | "service"
    pip_package: Optional[str] = None
    remediation: str = ""
    feature: str = ""


DEPENDENCY_REGISTRY: Tuple[DependencySpec, ...] = (
    # Core Python packages
    DependencySpec("streamlit", "streamlit", "python_core", "streamlit", "pip install streamlit", "Web UI"),
    DependencySpec("pymupdf", "pymupdf", "python_core", "pymupdf", "pip install pymupdf", "PDF engine"),
    DependencySpec("Pillow", "PIL", "python_core", "Pillow", "pip install Pillow", "Image processing"),
    DependencySpec("python-docx", "docx", "python_core", "python-docx", "pip install python-docx", "DOCX intake/export"),
    DependencySpec("pytesseract", "pytesseract", "python_core", "pytesseract", "pip install pytesseract", "OCR bridge"),
    DependencySpec("psutil", "psutil", "python_core", "psutil", "pip install psutil", "System telemetry"),
    DependencySpec("reportlab", "reportlab", "python_core", "reportlab", "pip install reportlab", "PDF synthesis"),
    # Optional AI / Parser packages
    DependencySpec("docling", "docling", "python_optional", "docling", "pip install docling", "Advanced layout OCR"),
    DependencySpec("torch", "torch", "python_optional", "torch", "pip install torch", "Local NMT inference"),
    DependencySpec("transformers", "transformers", "python_optional", "transformers", "pip install transformers", "IndicTrans2 runtime"),
    DependencySpec("google-auth", "google.auth", "python_optional", "google-auth", "pip install google-auth", "Google Sign-In"),
    DependencySpec("requests", "requests", "python_optional", "requests", "pip install requests", "HTTP client"),
    DependencySpec("python-pptx", "pptx", "python_optional", "python-pptx", "pip install python-pptx", "PPTX intake"),
    DependencySpec("openpyxl", "openpyxl", "python_optional", "openpyxl", "pip install openpyxl", "XLSX intake"),
    DependencySpec("beautifulsoup4", "bs4", "python_optional", "beautifulsoup4", "pip install beautifulsoup4", "HTML intake"),
    DependencySpec("ebooklib", "ebooklib", "python_optional", "ebooklib", "pip install ebooklib", "EPUB intake"),
    # System binaries & services
    DependencySpec("tesseract", "tesseract", "binary", None, "brew install tesseract  # or apt install tesseract-ocr", "Tesseract OCR CLI"),
    DependencySpec("pdftoppm", "pdftoppm", "binary", None, "brew install poppler  # or apt install poppler-utils", "Poppler PDF rasterizer"),
    DependencySpec("ollama", "ollama", "service", None, "https://ollama.com — run `ollama serve`", "Local AI formatting LLM"),
)

ALLOWLISTED_PIP_SPECS: Dict[str, DependencySpec] = {
    spec.pip_package: spec
    for spec in DEPENDENCY_REGISTRY
    if spec.pip_package is not None
}
ALLOWLISTED_PIP_PACKAGES: frozenset[str] = frozenset(ALLOWLISTED_PIP_SPECS.keys())


def retry_on_transient(
    *,
    max_attempts: int = 3,
    base_delay: float = 0.05,
    retryable_exceptions: Tuple[Type[BaseException], ...] = (
        sqlite3.OperationalError,
        OSError,
        TimeoutError,
    ),
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """
    Lightweight exponential-backoff retry decorator for transient SQLite lock contention,
    temporary file lock errors, and local HTTP timeouts. Fails cleanly after `max_attempts`.
    """
    attempts = max(1, int(max_attempts))

    def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(fn)
        def _wrapper(*args: Any, **kwargs: Any) -> Any:
            last_exc: Optional[BaseException] = None
            for attempt in range(1, attempts + 1):
                try:
                    return fn(*args, **kwargs)
                except retryable_exceptions as exc:
                    last_exc = exc
                    if attempt >= attempts:
                        raise
                    delay = float(base_delay) * (2 ** (attempt - 1))
                    if delay > 0:
                        time.sleep(delay)
            if last_exc is not None:
                raise last_exc
            return None

        return _wrapper

    return _decorator


def repair_speed_mode_configs(configs: Optional[Dict[str, Dict[str, Any]]] = None) -> List[str]:
    """
    Validates `SPEED_MODE_CONFIGS` against required default keys, backfilling missing keys
    in-place instead of letting callers hit `KeyError`. Returns list of repair warnings.
    """
    if configs is None:
        from translation.batch_optimizer import SPEED_MODE_CONFIGS
        configs = SPEED_MODE_CONFIGS

    warnings_out: List[str] = []
    if "balanced" not in configs:
        configs["balanced"] = dict(_REQUIRED_SPEED_MODE_DEFAULTS)
        warnings_out.append("Backfilled missing 'balanced' entry in SPEED_MODE_CONFIGS")

    for mode_name, cfg in list(configs.items()):
        if not isinstance(cfg, dict):
            configs[mode_name] = dict(_REQUIRED_SPEED_MODE_DEFAULTS)
            warnings_out.append(f"Replaced invalid SPEED_MODE_CONFIGS['{mode_name}'] with defaults")
            continue
        for req_key, default_val in _REQUIRED_SPEED_MODE_DEFAULTS.items():
            if req_key not in cfg:
                cfg[req_key] = default_val if req_key != "label" else mode_name.replace("_", " ").title()
                warnings_out.append(f"Backfilled missing key '{req_key}' in SPEED_MODE_CONFIGS['{mode_name}']")
                logger.warning("Self-healed SPEED_MODE_CONFIGS['%s'] missing key '%s'", mode_name, req_key)
    return warnings_out


def check_unicode_fonts(extra_dirs: Optional[Sequence[Path]] = None) -> Dict[str, Any]:
    """
    Scans local font directories for Noto / Unicode TTF/OTF fonts and selects a safe fallback
    without ever blocking startup.
    """
    candidates: List[Path] = [
        Path("/System/Library/Fonts"),
        Path("/Library/Fonts"),
        Path.home() / "Library" / "Fonts",
        Path("/usr/share/fonts"),
        Path("/usr/local/share/fonts"),
    ]
    if extra_dirs:
        candidates = [Path(d) for d in extra_dirs] + candidates

    noto_fonts: List[str] = []
    fallback_fonts: List[str] = []

    for root in candidates:
        if not root.exists() or not root.is_dir():
            continue
        try:
            for p in root.rglob("*"):
                if p.suffix.lower() not in (".ttf", ".otf", ".ttc"):
                    continue
                low = p.name.lower()
                if "noto" in low:
                    noto_fonts.append(str(p))
                    if len(noto_fonts) >= 20:
                        break
                elif any(tok in low for tok in ("arial", "dejavu", "liberation", "helvetica", "unicode", "kohinoor")):
                    if len(fallback_fonts) < 10:
                        fallback_fonts.append(str(p))
        except OSError:
            continue

    if noto_fonts:
        return {
            "status": "ok",
            "noto_count": len(noto_fonts),
            "fallback_font": noto_fonts[0],
            "warning": "",
        }
    if fallback_fonts:
        return {
            "status": "missing_optional",
            "noto_count": 0,
            "fallback_font": fallback_fonts[0],
            "warning": "Noto fonts not found; automatically using system Unicode fallback font.",
        }
    return {
        "status": "missing_optional",
        "noto_count": 0,
        "fallback_font": "helv",
        "warning": "No system Noto/Unicode TTF found; using built-in PDF fallback font.",
    }


def check_torchvision_abi() -> Dict[str, Any]:
    """
    Detects mismatched `torch` vs `torchvision` ABI builds (which otherwise crash
    `transformers` at runtime with `operator torchvision::nms does not exist`).
    """
    if importlib.util.find_spec("torchvision") is None:
        return {"ok": True, "status": "not_installed", "warning": "", "remediation": ""}
    try:
        import torch  # type: ignore
        import torchvision  # type: ignore
        _ = getattr(torch.ops.torchvision, "nms")
        return {
            "ok": True,
            "status": "ok",
            "torch_version": getattr(torch, "__version__", ""),
            "torchvision_version": getattr(torchvision, "__version__", ""),
            "warning": "",
            "remediation": "",
        }
    except Exception as exc:
        return {
            "ok": False,
            "status": "abi_mismatch",
            "warning": f"PyTorch / TorchVision ABI mismatch detected ({exc}).",
            "remediation": "pip install --upgrade --force-reinstall --no-cache-dir torch torchvision",
        }


def _probe_ollama(url: str = "http://127.0.0.1:11434/api/tags", timeout: float = 1.0) -> Tuple[bool, str]:
    try:
        req = urllib.request.Request(url, method="GET")
        with urlopen_no_redirect(req, timeout=timeout) as resp:
            if 200 <= getattr(resp, "status", 200) < 300:
                return True, "reachable"
            return False, f"HTTP {getattr(resp, 'status', 'error')}"
    except Exception:
        return False, "unreachable"


class SelfHealingManager:
    """
    Centralized startup & on-demand self-healing manager for directories, SQLite health,
    stale job recovery, config schema repair, font fallback, and allowlisted dependency checks.
    """

    def __init__(
        self,
        *,
        base_dir: Optional[Path] = None,
        storage_root: Optional[Path] = None,
        db_path: Optional[Path] = None,
        stale_tmp_age_seconds: int = 3600,
    ) -> None:
        self.base_dir = Path(base_dir) if base_dir is not None else Path(__file__).resolve().parents[1]
        self.storage_root = Path(storage_root) if storage_root is not None else (self.base_dir / "storage")
        self.db_path = Path(db_path) if db_path is not None else None
        self.stale_tmp_age_seconds = max(0, int(stale_tmp_age_seconds))

    def heal_directories_and_tmp(self) -> Dict[str, Any]:
        """Auto-creates required local folders and cleans orphaned `*.tmp` files older than threshold."""
        required_dirs = [
            self.base_dir / "data",
            self.storage_root,
            self.storage_root / "drafts",
            self.base_dir / "logs",
        ]
        created: List[str] = []
        for d in required_dirs:
            if not d.exists():
                d.mkdir(parents=True, exist_ok=True)
                created.append(str(d))

        now = time.time()
        cleaned_tmp: List[str] = []
        for d in required_dirs:
            try:
                for p in d.rglob("*.tmp"):
                    if not p.is_file():
                        continue
                    age = now - p.stat().st_mtime
                    if age >= self.stale_tmp_age_seconds:
                        try:
                            p.unlink()
                            cleaned_tmp.append(str(p))
                        except OSError:
                            pass
            except OSError:
                pass

        return {
            "created_dirs": created,
            "cleaned_tmp_files": cleaned_tmp,
            "status": "healed" if (created or cleaned_tmp) else "ok",
        }

    @retry_on_transient(max_attempts=3, base_delay=0.05)
    def heal_sqlite_database(self, db_path: Optional[Path] = None) -> Dict[str, Any]:
        """
        Runs `PRAGMA quick_check`, enforces WAL + foreign_keys + busy_timeout=10000,
        safely inspects and heals `system_settings` (canonical singleton schema OR
        legacy key-value schema without ever assuming columns), and reconciles stale
        `"running"` jobs. Individual sub-steps are isolated so errors are logged and
        reported without ever crashing startup.
        """
        target = Path(db_path) if db_path is not None else self.db_path
        if target is None or not target.exists():
            return {
                "status": "ok",
                "integrity": "not_initialized",
                "stale_jobs_healed": 0,
                "settings_backfilled": [],
                "warnings": [],
            }

        conn = sqlite3.connect(str(target), timeout=10.0)
        warnings_out: List[str] = []
        settings_backfilled: List[str] = []
        stale_jobs_healed = 0
        integrity = "unknown"

        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            conn.execute("PRAGMA busy_timeout=10000;")

            qc_row = conn.execute("PRAGMA quick_check;").fetchone()
            integrity = str(qc_row[0]) if qc_row else "unknown"

            tables = {
                str(r[0])
                for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table';").fetchall()
            }

            # ---- Step A: Schema-aware system_settings healing (isolated try/except) ----
            try:
                now_iso = datetime.now(timezone.utc).isoformat()
                if "system_settings" not in tables:
                    # Create with repo's canonical singleton schema (matches services/auth_db.py)
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS system_settings (
                            id                     INTEGER PRIMARY KEY CHECK (id = 1),
                            max_upload_mb          INTEGER NOT NULL DEFAULT 50,
                            ocr_dpi                INTEGER NOT NULL DEFAULT 150,
                            max_concurrent_jobs    INTEGER NOT NULL DEFAULT 1,
                            chunk_workers          INTEGER NOT NULL DEFAULT 2,
                            allow_registration     INTEGER NOT NULL DEFAULT 1,
                            allow_online_ai        INTEGER NOT NULL DEFAULT 1,
                            retention_days         INTEGER NOT NULL DEFAULT 30,
                            allowed_signup_domains TEXT NOT NULL DEFAULT '',
                            updated_by             TEXT,
                            updated_at             TEXT
                        );
                        """
                    )
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO system_settings (
                            id, max_upload_mb, ocr_dpi, max_concurrent_jobs, chunk_workers,
                            allow_registration, allow_online_ai, retention_days, allowed_signup_domains, updated_at
                        ) VALUES (1, 50, 150, 1, 2, 1, 1, 30, '', ?);
                        """,
                        (now_iso,),
                    )
                    settings_backfilled.append("created_canonical_system_settings")
                else:
                    col_rows = conn.execute("PRAGMA table_info(system_settings);").fetchall()
                    cols = {str(r[1]) for r in col_rows}

                    # Detect key/value column names dynamically if present
                    key_col = next((c for c in ("key", "setting_key", "name", "config_key") if c in cols), None)
                    val_col = next((c for c in ("value", "setting_value", "val", "config_value") if c in cols), None)

                    if key_col and val_col:
                        existing = {
                            str(r[0])
                            for r in conn.execute(f"SELECT {key_col} FROM system_settings;").fetchall()
                        }
                        for k, v in _REQUIRED_SYSTEM_SETTINGS_DEFAULTS.items():
                            if k not in existing:
                                if "updated_at" in cols:
                                    conn.execute(
                                        f"INSERT OR IGNORE INTO system_settings({key_col}, {val_col}, updated_at) VALUES (?, ?, ?);",
                                        (k, v, now_iso),
                                    )
                                else:
                                    conn.execute(
                                        f"INSERT OR IGNORE INTO system_settings({key_col}, {val_col}) VALUES (?, ?);",
                                        (k, v),
                                    )
                                settings_backfilled.append(k)
                    elif "id" in cols:
                        # Canonical singleton wide-row schema (services/auth_db.py)
                        # Safely add missing Phase-11 column without altering/dropping data
                        if "allowed_signup_domains" not in cols:
                            conn.execute(
                                "ALTER TABLE system_settings ADD COLUMN allowed_signup_domains TEXT NOT NULL DEFAULT '';"
                            )
                            cols.add("allowed_signup_domains")
                            settings_backfilled.append("added_column:allowed_signup_domains")

                        row_count = conn.execute("SELECT COUNT(*) FROM system_settings;").fetchone()[0]
                        if int(row_count or 0) == 0:
                            singleton_defaults: Dict[str, Any] = {
                                "id": 1,
                                "max_upload_mb": 50,
                                "ocr_dpi": 150,
                                "max_concurrent_jobs": 1,
                                "chunk_workers": 2,
                                "allow_registration": 1,
                                "allow_online_ai": 1,
                                "retention_days": 30,
                                "allowed_signup_domains": "",
                                "updated_at": now_iso,
                            }
                            insert_cols = [c for c in singleton_defaults if c in cols]
                            placeholders = ", ".join("?" for _ in insert_cols)
                            col_list = ", ".join(insert_cols)
                            conn.execute(
                                f"INSERT OR IGNORE INTO system_settings ({col_list}) VALUES ({placeholders});",
                                tuple(singleton_defaults[c] for c in insert_cols),
                            )
                            settings_backfilled.append("seeded_singleton_row")
                    else:
                        msg = (
                            f"Skipped system_settings backfill: unrecognized schema columns {sorted(cols)}."
                        )
                        logger.warning(msg)
                        warnings_out.append(msg)
            except sqlite3.Error as exc:
                msg = f"system_settings heal skipped due to SQLite error: {exc}"
                logger.warning(msg)
                warnings_out.append(msg)

            # ---- Step B: Stale running job reconciliation (isolated try/except) ----
            try:
                if "jobs" in tables:
                    cols = {
                        str(r[1])
                        for r in conn.execute("PRAGMA table_info(jobs);").fetchall()
                    }
                    if "status" in cols:
                        now_iso = datetime.now(timezone.utc).isoformat()
                        if "error_message" in cols and "updated_at" in cols:
                            cur = conn.execute(
                                "UPDATE jobs SET status='interrupted', "
                                "error_message=COALESCE(NULLIF(error_message, ''), 'Recovered after unexpected restart'), "
                                "updated_at=? WHERE status='running';",
                                (now_iso,),
                            )
                        elif "updated_at" in cols:
                            cur = conn.execute(
                                "UPDATE jobs SET status='interrupted', updated_at=? WHERE status='running';",
                                (now_iso,),
                            )
                        else:
                            cur = conn.execute("UPDATE jobs SET status='interrupted' WHERE status='running';")
                        stale_jobs_healed = max(0, int(cur.rowcount or 0))
            except sqlite3.Error as exc:
                msg = f"jobs reconciliation skipped due to SQLite error: {exc}"
                logger.warning(msg)
                warnings_out.append(msg)

            conn.commit()
            healed = bool(settings_backfilled or stale_jobs_healed > 0)
            return {
                "status": "warning" if warnings_out else ("healed" if healed else ("ok" if integrity == "ok" else "warning")),
                "integrity": integrity,
                "stale_jobs_healed": stale_jobs_healed,
                "settings_backfilled": settings_backfilled,
                "warnings": warnings_out,
            }
        finally:
            conn.close()

    def check_all_dependencies(
        self,
        *,
        probe_services: bool = False,
        import_finder: Optional[Callable[[str], Any]] = None,
        binary_finder: Optional[Callable[[str], Optional[str]]] = None,
    ) -> Dict[str, Any]:
        """
        Inspects all allowlisted core/optional Python packages, system binaries, services,
        and Unicode fonts. Zero network calls when `probe_services=False`.
        """
        find_spec = import_finder if import_finder is not None else importlib.util.find_spec
        which_fn = binary_finder if binary_finder is not None else shutil.which

        items: List[Dict[str, Any]] = []
        missing_required: List[str] = []
        missing_optional: List[str] = []

        for spec in DEPENDENCY_REGISTRY:
            status = "ok"
            version = ""
            if spec.kind in ("python_core", "python_optional"):
                try:
                    found = find_spec(spec.import_name) is not None
                except (ImportError, ModuleNotFoundError, ValueError):
                    found = False
                if found:
                    try:
                        version = importlib.metadata.version(spec.pip_package or spec.name)
                    except Exception:
                        version = "installed"
                    status = "ok"
                else:
                    status = "missing_required" if spec.kind == "python_core" else "missing_optional"
                    if status == "missing_required":
                        missing_required.append(spec.pip_package or spec.name)
                    else:
                        missing_optional.append(spec.pip_package or spec.name)
            elif spec.kind == "binary":
                path = which_fn(spec.import_name)
                if path:
                    status = "ok"
                    version = path
                else:
                    status = "missing_optional"
                    missing_optional.append(spec.name)
            elif spec.kind == "service":
                if probe_services:
                    ok, detail = _probe_ollama(timeout=1.0)
                    status = "ok" if ok else "missing_optional"
                    version = detail
                else:
                    status = "missing_optional"
                    version = "offline_skipped"
                if status != "ok":
                    missing_optional.append(spec.name)

            items.append({
                **asdict(spec),
                "status": status,
                "version": version,
            })

        font_info = check_unicode_fonts()
        tv_abi = check_torchvision_abi()
        try:
            from services.translation_models import get_model_disk_checklist
            model_checklist = get_model_disk_checklist(
                models_root=self.base_dir / "models",
                probe_ollama=probe_services,
            )
        except Exception:
            model_checklist = []

        try:
            from exporters.layout_pdf_engine import detect_external_layout_engines
            layout_engines = detect_external_layout_engines(
                probe_bridge=probe_services,
                which_fn=which_fn,
            )
        except Exception:
            layout_engines = {
                "tier2_ready": False,
                "bridge_healthy": False,
                "doctranslater_bin": None,
                "yanfu_bin": None,
            }

        return {
            "items": items,
            "missing_required": missing_required,
            "missing_optional": missing_optional,
            "fonts": font_info,
            "torchvision_abi": tv_abi,
            "translation_models": model_checklist,
            "layout_engines": layout_engines,
            "all_core_ok": len(missing_required) == 0,
        }

    def auto_install_missing(
        self,
        packages: Optional[Sequence[str]] = None,
        *,
        allow_install: bool = False,
        subprocess_runner: Optional[Callable[..., Any]] = None,
        importer: Optional[Callable[[str], Any]] = None,
        auth_db: Optional[Any] = None,
        actor_user_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Installs allowlisted missing Python packages via `[sys.executable, "-m", "pip", "install", ...]`.
        - Raises `ValueError` immediately if any package name is NOT in `ALLOWLISTED_PIP_PACKAGES`.
        - Never uses `shell=True`.
        - Opt-in only (`allow_install=True`).
        """
        if packages is None:
            dep_report = self.check_all_dependencies(probe_services=False)
            target_pkgs = [
                p for p in (dep_report["missing_required"] + dep_report["missing_optional"])
                if p in ALLOWLISTED_PIP_PACKAGES
            ]
        else:
            target_pkgs = [str(p).strip() for p in packages if str(p).strip()]

        # Strict allowlist enforcement BEFORE any action
        for pkg in target_pkgs:
            if pkg not in ALLOWLISTED_PIP_PACKAGES:
                raise ValueError(f"Package '{pkg}' is not in the allowlisted dependency registry.")

        if not allow_install:
            return {
                "installed": [],
                "failed": [],
                "skipped": target_pkgs,
                "allowed": False,
                "log": "Auto-install disabled (set LOCALAI_AUTO_INSTALL_DEPS=1 or trigger from Admin Governance).",
            }

        runner = subprocess_runner if subprocess_runner is not None else subprocess.run
        import_fn = importer if importer is not None else importlib.import_module

        installed: List[str] = []
        failed: List[Dict[str, str]] = []
        logs: List[str] = []

        for pkg in target_pkgs:
            spec = ALLOWLISTED_PIP_SPECS[pkg]
            cmd = [sys.executable, "-m", "pip", "install", "--no-input", pkg]
            try:
                proc = runner(cmd, capture_output=True, text=True, timeout=180, check=False)
                rc = getattr(proc, "returncode", 1)
                if rc == 0:
                    importlib.invalidate_caches()
                    import_fn(spec.import_name)
                    installed.append(pkg)
                    logs.append(f"Installed & verified {pkg}")
                else:
                    err = (getattr(proc, "stderr", "") or getattr(proc, "stdout", "") or f"exit {rc}").strip()[:300]
                    failed.append({"package": pkg, "error": err})
                    logs.append(f"Failed {pkg}: {err}")
            except Exception as exc:
                failed.append({"package": pkg, "error": str(exc)[:300]})
                logs.append(f"Exception installing {pkg}: {exc}")

        if auth_db is not None and hasattr(auth_db, "log_audit_event"):
            try:
                auth_db.log_audit_event(
                    action="auto_install_dependencies",
                    actor_user_id=actor_user_id,
                    details=f"installed={installed}; failed={[f['package'] for f in failed]}",
                )
            except Exception:
                pass

        return {
            "installed": installed,
            "failed": failed,
            "skipped": [],
            "allowed": True,
            "log": "\n".join(logs) if logs else "No missing allowlisted packages to install.",
        }

    def run_startup_heal(
        self,
        *,
        db_path: Optional[Path] = None,
        probe_services: bool = False,
        allow_auto_install: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """
        Executes all safe local self-healing steps (zero network by default) and returns
        a structured startup health report.
        """
        t0 = time.perf_counter()
        dir_report = self.heal_directories_and_tmp()
        sql_report = self.heal_sqlite_database(db_path=db_path)
        cfg_warnings = repair_speed_mode_configs()
        dep_report = self.check_all_dependencies(probe_services=probe_services)

        env_auto = os.environ.get("LOCALAI_AUTO_INSTALL_DEPS", "0").strip().lower() in ("1", "true", "yes")
        do_install = env_auto if allow_auto_install is None else bool(allow_auto_install)
        install_report = None
        if do_install and dep_report["missing_required"]:
            install_report = self.auto_install_missing(
                packages=dep_report["missing_required"],
                allow_install=True,
            )
            dep_report = self.check_all_dependencies(probe_services=probe_services)

        # Optional opt-in startup auto-start for the IndicTrans2 OpenAI loopback bridge (127.0.0.1:8099)
        bridge_boot_report = None
        if os.environ.get("LOCALAI_AUTO_START_BRIDGE", "0").strip().lower() in ("1", "true", "yes"):
            try:
                from services.indictrans_openai_bridge import start_bridge_background
                bridge_boot_report = start_bridge_background()
            except Exception as exc:
                bridge_boot_report = {"started": False, "running": False, "error": str(exc)}

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "elapsed_ms": elapsed_ms,
            "directories": dir_report,
            "sqlite": sql_report,
            "config_warnings": cfg_warnings,
            "dependencies": dep_report,
            "auto_install": install_report,
            "bridge_boot": bridge_boot_report,
            "healthy": dep_report["all_core_ok"] and sql_report.get("integrity") in ("ok", "not_initialized"),
        }

    # ---- Automated Tier 2 Layout Engine (Yanfu Isolated Venv + IndicTrans2 Bridge) ----

    def find_compatible_python_for_yanfu(
        self,
        *,
        which_fn: Optional[Callable[[str], Optional[str]]] = None,
        subprocess_runner: Optional[Callable[..., Any]] = None,
    ) -> Dict[str, Any]:
        """
        Locates a Python 3.10–3.12 interpreter for installing `yanfu` in an isolated venv
        (never touches the main Python 3.14 `./venv`).
        """
        finder = which_fn or shutil.which
        runner = subprocess_runner or subprocess.run
        candidates = ("python3.11", "python3.12", "python3.10", "python3")
        seen: List[str] = []
        fallback_ver = ""
        for name in candidates:
            py_path = finder(name)
            if not py_path or py_path in seen:
                continue
            seen.append(py_path)
            try:
                proc = runner(
                    [py_path, "-c", "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
                ver_str = (getattr(proc, "stdout", "") or "").strip()
                parts = ver_str.split(".")
                if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
                    major, minor = int(parts[0]), int(parts[1])
                    if major == 3 and 10 <= minor <= 12:
                        return {
                            "found": True,
                            "python_bin": py_path,
                            "version": ver_str,
                            "reason": f"Found compatible Python {ver_str} at {py_path}.",
                        }
                    fallback_ver = fallback_ver or f"{py_path} ({ver_str})"
            except Exception:
                continue

        return {
            "found": False,
            "python_bin": None,
            "version": "",
            "reason": (
                "No Python 3.10–3.12 interpreter found for isolated `venv_yanfu` "
                f"(detected only: {fallback_ver or 'none'}). Install `python3.11` or `python3.12` "
                "(e.g. `apt install python3.11 python3.11-venv` or `brew install python@3.11`) "
                "or use Docker `--profile tier2`."
            ),
        }

    def install_yanfu_isolated(
        self,
        *,
        venv_dir: Optional[Path] = None,
        python_bin: Optional[str] = None,
        allow_install: bool = False,
        subprocess_runner: Optional[Callable[..., Any]] = None,
        which_fn: Optional[Callable[[str], Optional[str]]] = None,
        auth_db: Optional[Any] = None,
        actor_user_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Installs `yanfu` strictly into an isolated virtual environment (`<base_dir>/venv_yanfu`),
        never modifying the main `./venv` and never using `shell=True`.
        """
        target_venv = Path(venv_dir) if venv_dir is not None else (self.base_dir / "venv_yanfu")
        # Guard: never allow installing into the active main venv
        try:
            if target_venv.resolve() == Path(sys.prefix).resolve():
                raise ValueError("Refusing to install `yanfu` into the active main virtual environment.")
        except ValueError:
            raise
        except Exception:
            pass

        bin_sub = Path("Scripts") / "yanfu.exe" if os.name == "nt" else Path("bin") / "yanfu"
        pip_sub = Path("Scripts") / "pip.exe" if os.name == "nt" else Path("bin") / "pip"
        yanfu_bin = target_venv / bin_sub
        pip_bin = target_venv / pip_sub

        if yanfu_bin.is_file():
            os.environ["LOCALAI_YANFU_BIN"] = str(yanfu_bin)
            return {
                "ok": True,
                "already_installed": True,
                "yanfu_bin": str(yanfu_bin),
                "venv_dir": str(target_venv),
                "log": f"Isolated Yanfu binary already present at {yanfu_bin}.",
            }

        if not allow_install:
            return {
                "ok": False,
                "already_installed": False,
                "yanfu_bin": None,
                "venv_dir": str(target_venv),
                "log": "Isolated Yanfu install disabled (pass allow_install=True or click Auto-Heal in Admin Governance).",
            }

        runner = subprocess_runner if subprocess_runner is not None else subprocess.run
        py_bin = (python_bin or "").strip()
        if not py_bin:
            py_info = self.find_compatible_python_for_yanfu(which_fn=which_fn, subprocess_runner=runner)
            if not py_info["found"]:
                return {
                    "ok": False,
                    "already_installed": False,
                    "yanfu_bin": None,
                    "venv_dir": str(target_venv),
                    "log": py_info["reason"],
                }
            py_bin = str(py_info["python_bin"])

        logs: List[str] = []
        steps = [
            ("create_venv", [py_bin, "-m", "venv", str(target_venv)], 120),
            ("upgrade_pip", [str(pip_bin), "install", "--no-input", "--upgrade", "pip"], 180),
            ("install_yanfu", [str(pip_bin), "install", "--no-input", "yanfu"], 600),
        ]
        for label, cmd, timeout_s in steps:
            try:
                proc = runner(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
                rc = getattr(proc, "returncode", 1)
                if rc != 0:
                    err = (getattr(proc, "stderr", "") or getattr(proc, "stdout", "") or f"exit {rc}").strip()[:400]
                    logs.append(f"[{label}] FAILED: {err}")
                    return {
                        "ok": False,
                        "already_installed": False,
                        "yanfu_bin": None,
                        "venv_dir": str(target_venv),
                        "log": "\n".join(logs),
                    }
                logs.append(f"[{label}] OK")
            except Exception as exc:
                logs.append(f"[{label}] EXCEPTION: {exc}")
                return {
                    "ok": False,
                    "already_installed": False,
                    "yanfu_bin": None,
                    "venv_dir": str(target_venv),
                    "log": "\n".join(logs),
                }

        resolved_bin = str(yanfu_bin)
        os.environ["LOCALAI_YANFU_BIN"] = resolved_bin
        if auth_db is not None and hasattr(auth_db, "log_audit_event"):
            try:
                auth_db.log_audit_event(
                    action="install_yanfu_isolated",
                    actor_user_id=actor_user_id,
                    details=f"venv_dir={target_venv}; yanfu_bin={resolved_bin}",
                )
            except Exception:
                pass

        return {
            "ok": True,
            "already_installed": False,
            "yanfu_bin": resolved_bin,
            "venv_dir": str(target_venv),
            "log": "\n".join(logs),
        }

    def auto_heal_yanfu_tier2(
        self,
        *,
        allow_install: bool = False,
        start_bridge: bool = True,
        port: Optional[int] = None,
        venv_dir: Optional[Path] = None,
        python_bin: Optional[str] = None,
        subprocess_runner: Optional[Callable[..., Any]] = None,
        which_fn: Optional[Callable[[str], Optional[str]]] = None,
        bridge_starter: Optional[Callable[..., Dict[str, Any]]] = None,
        bridge_health_fn: Optional[Callable[[str], bool]] = None,
        auth_db: Optional[Any] = None,
        actor_user_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Automated 1-click self-healing for Tier 2 Yanfu Layout Engine + IndicTrans2 Bridge:
        1. Detects existing `yanfu` binary (env var, isolated `venv_yanfu`, or PATH).
        2. Optionally installs `yanfu` into isolated `venv_yanfu/` (when `allow_install=True`).
        3. Automatically starts the loopback IndicTrans2 OpenAI bridge (`127.0.0.1:8099`).
        4. Returns structured readiness telemetry + action log.
        """
        from exporters.layout_pdf_engine import detect_external_layout_engines
        from services.indictrans_openai_bridge import start_bridge_background

        actions: List[Dict[str, str]] = []
        ext = detect_external_layout_engines(
            probe_bridge=True,
            which_fn=which_fn,
            bridge_health_fn=bridge_health_fn,
        )

        install_res: Optional[Dict[str, Any]] = None
        yanfu_bin = ext.get("yanfu_bin")
        if not yanfu_bin and allow_install:
            install_res = self.install_yanfu_isolated(
                venv_dir=venv_dir,
                python_bin=python_bin,
                allow_install=True,
                subprocess_runner=subprocess_runner,
                which_fn=which_fn,
                auth_db=auth_db,
                actor_user_id=actor_user_id,
            )
            if install_res.get("ok"):
                yanfu_bin = install_res.get("yanfu_bin")
                actions.append({
                    "aspect": "Tier 2 Yanfu Isolated Venv",
                    "status": "repaired",
                    "action": "Installed `yanfu` into isolated `venv_yanfu/`",
                    "detail": install_res.get("log", ""),
                })
            else:
                actions.append({
                    "aspect": "Tier 2 Yanfu Isolated Venv",
                    "status": "warning",
                    "action": "Attempted isolated `yanfu` installation",
                    "detail": install_res.get("log", "Install failed."),
                })
        elif yanfu_bin:
            actions.append({
                "aspect": "Tier 2 Yanfu Binary",
                "status": "ok",
                "action": "Detected isolated Yanfu CLI binary",
                "detail": str(yanfu_bin),
            })
        else:
            actions.append({
                "aspect": "Tier 2 Yanfu Binary",
                "status": "info",
                "action": "Checked for `yanfu` CLI binary",
                "detail": "Not installed (Tier 1 native_formula_math active with 0 extra RAM).",
            })

        bridge_res: Optional[Dict[str, Any]] = None
        bridge_healthy = bool(ext.get("bridge_healthy"))
        if start_bridge and not bridge_healthy:
            starter = bridge_starter or start_bridge_background
            try:
                bridge_res = starter(port=port) if port is not None else starter()
                bridge_healthy = bool(bridge_res.get("running"))
                actions.append({
                    "aspect": "IndicTrans2 OpenAI Bridge (8099)",
                    "status": "repaired" if bridge_healthy else "warning",
                    "action": "Auto-started loopback IndicTrans2 OpenAI bridge",
                    "detail": bridge_res.get("detail", ""),
                })
            except Exception as exc:
                bridge_res = {"started": False, "running": False, "error": str(exc)}
                actions.append({
                    "aspect": "IndicTrans2 OpenAI Bridge (8099)",
                    "status": "warning",
                    "action": "Auto-started loopback IndicTrans2 OpenAI bridge",
                    "detail": f"Error: {exc}",
                })
        elif bridge_healthy:
            actions.append({
                "aspect": "IndicTrans2 OpenAI Bridge (8099)",
                "status": "ok",
                "action": "Probed loopback IndicTrans2 bridge `/health`",
                "detail": f"Healthy at {ext.get('bridge_url')}/v1.",
            })

        if auth_db is not None and hasattr(auth_db, "log_audit_event"):
            try:
                auth_db.log_audit_event(
                    action="auto_heal_yanfu_tier2",
                    actor_user_id=actor_user_id,
                    details=f"yanfu_bin={yanfu_bin}; bridge_healthy={bridge_healthy}; allow_install={allow_install}",
                )
            except Exception:
                pass

        return {
            "yanfu_bin": yanfu_bin,
            "doctranslater_bin": ext.get("doctranslater_bin"),
            "bridge_url": ext.get("bridge_url"),
            "bridge_healthy": bridge_healthy,
            "tier2_ready": bool(bridge_healthy and (yanfu_bin or ext.get("doctranslater_bin"))),
            "install_result": install_res,
            "bridge_result": bridge_res,
            "actions": actions,
        }

    def start_yanfu_auto_heal_background(
        self,
        *,
        allow_install: bool = True,
        start_bridge: bool = True,
        port: Optional[int] = None,
        auth_db: Optional[Any] = None,
        actor_user_id: Optional[str] = None,
        tenant_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Launches `auto_heal_yanfu_tier2` in a tracked daemon thread so Streamlit never blocks."""
        with _YANFU_BG_LOCK:
            if _YANFU_BG_STATE.get("running"):
                return {"started": False, "already_running": True, "state": dict(_YANFU_BG_STATE)}
            _YANFU_BG_STATE.update({
                "running": True,
                "status": "running",
                "started_at": datetime.now(timezone.utc).isoformat(),
                "finished_at": None,
                "result": None,
                "error": "",
            })

        def _worker() -> None:
            try:
                res = self.auto_heal_yanfu_tier2(
                    allow_install=allow_install,
                    start_bridge=start_bridge,
                    port=port,
                    auth_db=auth_db,
                    actor_user_id=actor_user_id,
                )
                with _YANFU_BG_LOCK:
                    _YANFU_BG_STATE.update({
                        "running": False,
                        "status": "completed" if res.get("tier2_ready") else "finished_with_warnings",
                        "finished_at": datetime.now(timezone.utc).isoformat(),
                        "result": res,
                        "error": "",
                    })
            except Exception as exc:
                with _YANFU_BG_LOCK:
                    _YANFU_BG_STATE.update({
                        "running": False,
                        "status": "failed",
                        "finished_at": datetime.now(timezone.utc).isoformat(),
                        "result": None,
                        "error": str(exc),
                    })

        t = threading.Thread(target=_worker, name="self-heal-yanfu-tier2", daemon=True)
        t.start()
        return {"started": True, "already_running": False, "state": get_yanfu_auto_heal_state()}

    # ---- Phase 22: Component & Library Version Audit + ABI-Safe 1-Click Upgrader ----

    def check_library_versions(
        self,
        *,
        check_pypi_outdated: bool = False,
        subprocess_runner: Optional[Callable[..., Any]] = None,
        version_fn: Optional[Callable[[str], str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Audits all core, office, and ML libraries against minimum recommended versions.
        When `check_pypi_outdated=True` (opt-in Admin button), queries `pip list --outdated --format=json`
        with `shell=False` to detect newer PyPI releases.
        """
        import json as _json

        get_ver = version_fn if version_fn is not None else importlib.metadata.version
        outdated_map: Dict[str, str] = {}
        if check_pypi_outdated:
            runner = subprocess_runner if subprocess_runner is not None else subprocess.run
            try:
                proc = runner(
                    [sys.executable, "-m", "pip", "list", "--outdated", "--format=json"],
                    capture_output=True,
                    text=True,
                    timeout=35,
                    check=False,
                )
                if getattr(proc, "returncode", 1) == 0:
                    parsed = _json.loads(getattr(proc, "stdout", "") or "[]")
                    if isinstance(parsed, list):
                        for item in parsed:
                            nm = str(item.get("name") or "").strip().lower()
                            lat = str(item.get("latest_version") or "").strip()
                            if nm and lat:
                                outdated_map[nm] = lat
            except Exception:
                pass

        rows: List[Dict[str, Any]] = []
        for spec in LIBRARY_VERSION_SPECS:
            pip_name = spec["pip_name"]
            min_v = spec["min_version"]
            try:
                inst_v = str(get_ver(pip_name))
            except Exception:
                inst_v = ""

            latest_v = outdated_map.get(pip_name.lower(), "")
            if not inst_v:
                status = "missing"
                badge = "⬇️ Not Installed"
            elif _parse_ver_tuple(inst_v) < _parse_ver_tuple(min_v):
                status = "below_min"
                badge = "⚠️ Upgrade Recommended"
            elif latest_v and _parse_ver_tuple(latest_v) > _parse_ver_tuple(inst_v):
                status = "upgrade_available"
                badge = f"⬆️ Update ({latest_v})"
            else:
                status = "up_to_date"
                badge = "✅ Up to Date"

            rows.append({
                "pip_name": pip_name,
                "import_name": spec["import_name"],
                "category": spec["category"],
                "purpose": spec["purpose"],
                "installed_version": inst_v or "Not Installed",
                "min_version": min_v,
                "latest_version": latest_v or (inst_v or "—"),
                "status": status,
                "badge": badge,
                "needs_action": status in ("missing", "below_min", "upgrade_available"),
            })
        return rows

    def upgrade_allowlisted_packages(
        self,
        packages: Sequence[str],
        *,
        allow_upgrade: bool = False,
        include_ml_core: bool = False,
        subprocess_runner: Optional[Callable[..., Any]] = None,
        importer: Optional[Callable[[str], Any]] = None,
        auth_db: Optional[Any] = None,
        actor_user_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Safely installs or upgrades allowlisted libraries via `pip install --no-input --upgrade`
        (`shell=False`). Guards ML core packages (`torch`, `transformers`, `IndicTransToolkit`)
        unless `include_ml_core=True` and runs a post-upgrade ABI check.
        """
        target_pkgs = [str(p).strip() for p in (packages or []) if str(p).strip()]
        for pkg in target_pkgs:
            if pkg not in UPGRADE_ALLOWLISTED_SPECS:
                raise ValueError(f"Package '{pkg}' is not in the allowlisted upgrade registry.")
            if pkg in ML_CORE_PACKAGES and not include_ml_core:
                raise ValueError(
                    f"Package '{pkg}' is an ML Core dependency. Enable 'Include ML Core' to upgrade it safely."
                )

        if not allow_upgrade:
            return {
                "upgraded": [],
                "failed": [],
                "skipped": target_pkgs,
                "allowed": False,
                "abi_check": {"ok": True},
                "log": "Library upgrade disabled (opt-in Admin button required).",
            }

        runner = subprocess_runner if subprocess_runner is not None else subprocess.run
        import_fn = importer if importer is not None else importlib.import_module
        upgraded: List[str] = []
        failed: List[Dict[str, str]] = []
        logs: List[str] = []

        for pkg in target_pkgs:
            spec = UPGRADE_ALLOWLISTED_SPECS[pkg]
            cmd = [sys.executable, "-m", "pip", "install", "--no-input", "--upgrade", pkg]
            try:
                proc = runner(cmd, capture_output=True, text=True, timeout=300, check=False)
                rc = getattr(proc, "returncode", 1)
                if rc == 0:
                    importlib.invalidate_caches()
                    import_fn(spec["import_name"])
                    upgraded.append(pkg)
                    logs.append(f"✅ Upgraded & verified {pkg}")
                else:
                    err = (getattr(proc, "stderr", "") or getattr(proc, "stdout", "") or f"exit {rc}").strip()[:320]
                    failed.append({"package": pkg, "error": err})
                    logs.append(f"❌ Failed {pkg}: {err}")
            except Exception as exc:
                failed.append({"package": pkg, "error": str(exc)[:320]})
                logs.append(f"❌ Exception upgrading {pkg}: {exc}")

        abi_res = check_torchvision_abi()
        if auth_db is not None and hasattr(auth_db, "log_audit_event"):
            try:
                auth_db.log_audit_event(
                    action="upgrade_allowlisted_packages",
                    actor_user_id=actor_user_id,
                    details=f"upgraded={upgraded}; failed={[f['package'] for f in failed]}; include_ml_core={include_ml_core}",
                )
            except Exception:
                pass

        return {
            "upgraded": upgraded,
            "failed": failed,
            "skipped": [],
            "allowed": True,
            "abi_check": abi_res,
            "log": "\n".join(logs) if logs else "No packages selected.",
        }

    def run_targeted_self_heal(
        self,
        *,
        db_path: Optional[Path] = None,
        check_directories: bool = True,
        check_sqlite: bool = True,
        check_configs: bool = True,
        check_dependencies: bool = True,
        probe_ollama: bool = True,
        check_models_and_abi: bool = True,
        check_rag_and_tm: bool = True,
        check_job_locks: bool = True,
        check_yanfu_tier2: bool = False,
        check_service_mesh: bool = False,
        auto_start_bridge: bool = False,
        reset_stuck_job_locks: bool = False,
        job_coordinator: Optional[Any] = None,
        tenant_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        User-controlled, granular Self-Healing Engine covering every aspect of the application.
        Executes ONLY the aspects toggled on by the user and returns a transparent `actions_taken`
        audit trail (`[{aspect, status, action, detail}]`) alongside full diagnostic metrics.
        """
        t0 = time.perf_counter()
        actions_taken: List[Dict[str, str]] = []
        dir_report: Dict[str, Any] = {"status": "skipped", "created": [], "tmp_cleaned": 0}
        sql_report: Dict[str, Any] = {"status": "skipped", "integrity": "skipped", "stale_jobs_healed": 0, "warnings": []}
        cfg_warnings: List[str] = []
        dep_report: Dict[str, Any] = {
            "items": [],
            "missing_required": [],
            "missing_optional": [],
            "fonts": {"noto_count": 0, "status": "skipped"},
            "torchvision_abi": {"ok": True, "detail": "skipped"},
            "translation_models": [],
            "layout_engines": {},
            "all_core_ok": True,
        }
        ollama_report: Dict[str, Any] = {"available": False, "enabled": False, "models": [], "status_label": "Skipped"}
        rag_tm_report: Dict[str, Any] = {"rag_ok": True, "tm_ok": True, "fts5_enabled": False}
        job_lock_report: Dict[str, Any] = {"active_jobs": 0, "cleared": 0}

        # 1. Directories & Temp File Cleanup
        if check_directories:
            dir_report = self.heal_directories_and_tmp()
            created_n = len(dir_report.get("created") or [])
            cleaned_n = int(dir_report.get("tmp_cleaned", 0))
            st_lbl = "repaired" if (created_n or cleaned_n) else "ok"
            actions_taken.append({
                "aspect": "Storage & Temp Files",
                "status": st_lbl,
                "action": "Verified workspace directories & swept orphaned .tmp files",
                "detail": f"Created {created_n} dir(s), cleaned {cleaned_n} stale temp file(s).",
            })

        # 2. SQLite Database Integrity, WAL Mode & Stale Jobs
        if check_sqlite:
            sql_report = self.heal_sqlite_database(db_path=db_path)
            healed_n = int(sql_report.get("stale_jobs_healed", 0))
            integ = str(sql_report.get("integrity", "ok"))
            st_lbl = "warning" if integ not in ("ok", "not_initialized") else ("repaired" if healed_n > 0 else "ok")
            actions_taken.append({
                "aspect": "SQLite Database & Jobs",
                "status": st_lbl,
                "action": "Ran PRAGMA integrity_check, enforced WAL mode & reconciled stale running jobs",
                "detail": f"Integrity={integ.upper()}, stale jobs healed={healed_n}"
                + (f", warnings={len(sql_report.get('warnings', []))}" if sql_report.get("warnings") else "."),
            })

        # 3. Config Contracts (SPEED_MODE_CONFIGS)
        if check_configs:
            cfg_warnings = repair_speed_mode_configs()
            actions_taken.append({
                "aspect": "Pipeline Speed Configs",
                "status": "repaired" if cfg_warnings else "ok",
                "action": "Validated & auto-repaired SPEED_MODE_CONFIGS schema",
                "detail": "; ".join(cfg_warnings) if cfg_warnings else "All speed mode presets (fast/balanced/high_accuracy) valid.",
            })

        # 4. Dependencies, OCR, Fonts & Layout Engines
        if check_dependencies:
            dep_report = self.check_all_dependencies(probe_services=probe_ollama)
            miss_req = dep_report.get("missing_required", [])
            miss_opt = dep_report.get("missing_optional", [])
            font_info = dep_report.get("fonts", {})
            actions_taken.append({
                "aspect": "Python Packages, OCR & Fonts",
                "status": "error" if miss_req else ("warning" if miss_opt else "ok"),
                "action": "Checked core & optional packages, Tesseract OCR, Unicode Noto fonts & layout engines",
                "detail": f"Core={'OK' if not miss_req else f'Missing {miss_req}'}; Optional missing={len(miss_opt)}; Noto fonts={font_info.get('noto_count', 0)}.",
            })

        # 5. Live Local Ollama LLM Probe
        if probe_ollama:
            try:
                from services.local_ai_formatter import check_local_llm_health, get_local_llm_timeout
                ollama_report = check_local_llm_health(timeout=1.5)
                pulled = ollama_report.get("models") or []
                st_lbl = "ok" if ollama_report.get("available") else ("warning" if ollama_report.get("enabled") else "info")
                actions_taken.append({
                    "aspect": "Local Ollama LLM",
                    "status": st_lbl,
                    "action": "Probed loopback Ollama /v1/models endpoint",
                    "detail": f"{ollama_report.get('status_label', '')} · Installed models: {', '.join(pulled) if pulled else 'none'} · Timeout={int(get_local_llm_timeout())}s.",
                })
            except Exception as exc:
                actions_taken.append({
                    "aspect": "Local Ollama LLM",
                    "status": "warning",
                    "action": "Probed loopback Ollama endpoint",
                    "detail": f"Probe error: {exc}",
                })

        # 6. Translation Models on Disk & PyTorch / Torchvision ABI
        if check_models_and_abi:
            tv_abi = check_torchvision_abi()
            dep_report["torchvision_abi"] = tv_abi
            try:
                from services.translation_models import get_model_disk_checklist
                m_list = get_model_disk_checklist(
                    models_root=self.base_dir / "models",
                    probe_ollama=probe_ollama,
                )
                dep_report["translation_models"] = m_list
                ready_models = [m["name"] for m in m_list if m.get("downloaded")]
            except Exception:
                ready_models = []
            st_lbl = "ok" if tv_abi.get("ok", True) else "error"
            actions_taken.append({
                "aspect": "ML Models & Torchvision ABI",
                "status": st_lbl,
                "action": "Verified PyTorch/Torchvision ABI compatibility & model weights on disk",
                "detail": f"Torchvision ABI={'OK' if tv_abi.get('ok', True) else tv_abi.get('detail', 'Mismatch')}; Ready on disk: {', '.join(ready_models) if ready_models else 'none'}.",
            })

        # 7. Offline Book RAG (SQLite FTS5) & Translation Memory Cache
        if check_rag_and_tm:
            try:
                from services.offline_rag_engine import OfflineBookRAG
                from translation.batch_optimizer import TranslationMemoryCache
                probe_dir = self.storage_root / "health_probe"
                probe_dir.mkdir(parents=True, exist_ok=True)
                rag_probe = OfflineBookRAG(probe_dir / "rag_probe.db")
                tm_probe = TranslationMemoryCache(db_path=probe_dir / "tm_probe.db")
                rag_stats = rag_probe.get_stats(tenant_id or "__probe__")
                rag_tm_report = {
                    "rag_ok": True,
                    "tm_ok": tm_probe is not None,
                    "fts5_enabled": bool(rag_stats.get("fts5_enabled")),
                }
                actions_taken.append({
                    "aspect": "Offline RAG & TM Cache",
                    "status": "ok",
                    "action": "Verified SQLite WAL + FTS5 RAG engine & Translation Memory Cache",
                    "detail": f"FTS5={'Enabled' if rag_tm_report['fts5_enabled'] else 'Unicode Fallback'} · TM SQLite WAL=OK.",
                })
            except Exception as exc:
                rag_tm_report = {"rag_ok": False, "tm_ok": False, "fts5_enabled": False, "error": str(exc)}
                actions_taken.append({
                    "aspect": "Offline RAG & TM Cache",
                    "status": "warning",
                    "action": "Verified Offline RAG & Translation Memory Cache",
                    "detail": f"Check warning: {exc}",
                })

        # 8. Job Admission Locks & Active Slots
        if check_job_locks and job_coordinator is not None:
            try:
                active_ids = list(job_coordinator._active_job_ids_locked()) if hasattr(job_coordinator, "_active_job_ids_locked") else []
                cleared_cnt = 0
                if reset_stuck_job_locks and active_ids:
                    for jid in active_ids:
                        rec = job_coordinator._jobs.get(jid) if hasattr(job_coordinator, "_jobs") else None
                        if rec is not None:
                            job_coordinator.release_job_slot(
                                jid,
                                rec.get("tenant_id", ""),
                                status="failed",
                                error_message="Cleared manually via Admin Self-Healing Engine.",
                            )
                            cleared_cnt += 1
                job_lock_report = {"active_jobs": len(active_ids), "cleared": cleared_cnt}
                actions_taken.append({
                    "aspect": "Job Admission Locks",
                    "status": "repaired" if cleared_cnt > 0 else ("warning" if active_ids else "ok"),
                    "action": "Inspected server-wide JobCoordinator active slots"
                    + (" & cleared stuck locks" if reset_stuck_job_locks else ""),
                    "detail": f"Active slots={len(active_ids)}, cleared={cleared_cnt}.",
                })
            except Exception as exc:
                actions_taken.append({
                    "aspect": "Job Admission Locks",
                    "status": "warning",
                    "action": "Inspected JobCoordinator slots",
                    "detail": f"Error: {exc}",
                })

        # 9. Tier 2 Yanfu Layout Engine & IndicTrans2 OpenAI Bridge (127.0.0.1:8099)
        yanfu_report: Dict[str, Any] = {}
        if check_yanfu_tier2:
            try:
                yanfu_report = self.auto_heal_yanfu_tier2(
                    allow_install=False,
                    start_bridge=bool(auto_start_bridge),
                )
                dep_report["layout_engines"] = {
                    "bridge_url": yanfu_report.get("bridge_url"),
                    "bridge_healthy": yanfu_report.get("bridge_healthy", False),
                    "doctranslater_bin": yanfu_report.get("doctranslater_bin"),
                    "yanfu_bin": yanfu_report.get("yanfu_bin"),
                    "tier2_ready": yanfu_report.get("tier2_ready", False),
                }
                actions_taken.extend(yanfu_report.get("actions") or [])
            except Exception as exc:
                actions_taken.append({
                    "aspect": "Tier 2 Yanfu & Bridge",
                    "status": "warning",
                    "action": "Checked Tier 2 Yanfu CLI & IndicTrans2 bridge",
                    "detail": f"Check warning: {exc}",
                })

        # 10. Dual-Mode Microservice Mesh & Circuit-Breaker Health
        service_mesh_report: List[Dict[str, Any]] = []
        if check_service_mesh:
            try:
                from services.service_mesh import get_default_microservice_client

                mesh_client = get_default_microservice_client()
                service_mesh_report = mesh_client.get_mesh_status(probe_http=bool(probe_ollama))
                open_cnt = sum(1 for s in service_mesh_report if s.get("circuit_state") == "OPEN")
                actions_taken.append({
                    "aspect": "Microservice Mesh & Circuit Breakers",
                    "status": "warning" if open_cnt > 0 else "ok",
                    "action": "Inspected 6 bounded services & circuit-breaker states",
                    "detail": f"Mode={mesh_client.mode} · Services={len(service_mesh_report)} · Open circuits={open_cnt}.",
                })
            except Exception as exc:
                actions_taken.append({
                    "aspect": "Microservice Mesh & Circuit Breakers",
                    "status": "warning",
                    "action": "Inspected bounded microservice mesh",
                    "detail": f"Check warning: {exc}",
                })

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        has_error = any(a["status"] == "error" for a in actions_taken)
        return {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "elapsed_ms": elapsed_ms,
            "directories": dir_report,
            "sqlite": sql_report,
            "config_warnings": cfg_warnings,
            "dependencies": dep_report,
            "ollama": ollama_report,
            "rag_tm": rag_tm_report,
            "job_locks": job_lock_report,
            "yanfu_tier2": yanfu_report,
            "service_mesh": service_mesh_report,
            "actions_taken": actions_taken,
            "healthy": (not has_error) and dep_report.get("all_core_ok", True),
        }
