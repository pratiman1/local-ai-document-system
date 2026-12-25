"""
services/ai_usage_ledger.py
---------------------------
SQLite WAL-backed AI Usage Ledger, Cost Estimator, Pre-Execution Consent Guard,
and Admin RBAC Per-User Monthly Cost Budget Engine for KLINGUA AI.

Guarantees:
- Zero external dependencies (100% Python stdlib `sqlite3`, `threading`, `datetime`).
- Stores ONLY usage metadata (user, role, provider, model, action, book title, tokens, USD cost,
  consent flag, latency). NEVER stores document text, prompts, or API keys.
- Strictly enforces Admin-only RBAC on budget/policy writes (`role == 'admin'`).
- Context-local current actor (`set_current_ai_actor` / `get_current_ai_actor`), with a tenant-context
  resolver for worker threads, so every AI call is budget-checked and logged per user.
- Atomic budget reservations (`reserve_budget` -> `record_ai_usage(reservation_id=...)` / `release_reservation`)
  so concurrent calls cannot all pass the same stale spend total.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import logging
import os
import sqlite3
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

from services.storage_manager import get_default_storage_root

logger = logging.getLogger(__name__)

USD_TO_INR_APPROX = 93.0  # December 2026

# Published / conservative per-1M-token USD rates (input_per_1m, output_per_1m)
MODEL_PRICING_PER_1M_USD: Dict[str, Tuple[float, float]] = {
    # DigitalOcean Serverless Inference models
    "llama3.3-70b-instruct": (0.65, 0.65),
    "llama3.3-instruct-70b": (0.65, 0.65),
    "meta-llama/meta-llama-3.3-70b-instruct": (0.65, 0.65),
    "llama3-8b-instruct": (0.20, 0.20),
    "deepseek-r1-distill-llama-70b": (0.99, 0.99),
    "openai-gpt-oss-120b": (0.75, 1.50),
    "openai-gpt-oss-20b": (0.25, 0.50),
    "mistral-nemo-instruct-2407": (0.30, 0.30),
    "qwen3-32b": (0.40, 0.80),
    "anthropic-claude-3.5-sonnet": (3.00, 15.00),
    # docs.digitalocean.com/products/inference/details/pricing, December 2026
    "openai-gpt-6.2-sol": (2.00, 10.00),
    "openai-gpt-6-1-sol": (2.00, 10.00),
    "openai-gpt-6.1-terra": (1.00, 5.00),
    "openai-gpt-6-luna": (0.10, 0.50),
    "openai-gpt-4.1": (2.00, 8.00),
    "anthropic-claude-opus-5.5": (4.00, 20.00),
    "anthropic-claude-sonnet-5.5": (2.00, 10.00),
    "anthropic-claude-4.6-sonnet": (3.00, 15.00),
    "qwen3.8-max": (2.00, 6.00),
    "deepseek-v4-pro-0813": (1.32, 3.96),
    # External cloud fallbacks
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
    # Local Ollama (zero cloud API cost)
    "ollama": (0.0, 0.0),
}

_DEFAULT_PAID_RATE: Tuple[float, float] = (0.65, 0.65)
_FREE_PROVIDERS = frozenset({"ollama", "human_only", "offline_rules", "local_llm"})

# Active user for automatic budget enforcement & usage logging.
# A ContextVar (not threading.local) so `contextvars.copy_context()` can carry it into workers.
_ACTOR_VAR: ContextVar[Optional[Any]] = ContextVar("localai_ai_actor", default=None)

# Worker threads (ThreadPoolExecutor, background jobs) do NOT inherit the Streamlit thread's
# context, but they always run inside `tenant_job_scope(ctx)`. The web app registers a resolver
# that maps (tenant_id, user_id) -> authenticated user so those calls are still attributed.
_ACTOR_RESOLVER: Optional[Callable[[str, str], Optional[Any]]] = None
# (tenant_id, user_id) of the background job this thread works for, for jobs without a tenant context.
_JOB_OWNER_VAR: ContextVar[Tuple[str, str]] = ContextVar("localai_ai_job_owner", default=("", ""))
_ACTOR_CACHE: Dict[Tuple[str, str], Tuple[float, Optional[Any]]] = {}
_ACTOR_CACHE_LOCK = threading.Lock()
_ACTOR_CACHE_TTL_S = 60.0
_ACTOR_CACHE_NEGATIVE_TTL_S = 5.0
_ACTOR_CACHE_MAX = 512


def set_current_ai_actor(actor: Optional[Any]) -> None:
    """Binds the authenticated user for the current request/worker context."""
    _ACTOR_VAR.set(actor)


def set_ai_job_owner(tenant_id: str, user_id: str) -> None:
    """Charges the AI calls of this background thread to the owner of its job."""
    _JOB_OWNER_VAR.set((str(tenant_id or ""), str(user_id or "")))


def register_actor_resolver(resolver: Optional[Callable[[str, str], Optional[Any]]]) -> None:
    """Registers `(tenant_id, user_id) -> user | None`, used to attribute AI calls made in worker threads."""
    global _ACTOR_RESOLVER
    _ACTOR_RESOLVER = resolver
    with _ACTOR_CACHE_LOCK:
        _ACTOR_CACHE.clear()


def _actor_from_tenant_context() -> Optional[Any]:
    resolver = _ACTOR_RESOLVER
    if resolver is None:
        return None
    try:
        from services.tenant_context import get_current_tenant_context

        ctx = get_current_tenant_context()
    except Exception:
        ctx = None
    key = (ctx.tenant_id, ctx.user_id) if ctx is not None and ctx.user_id else _JOB_OWNER_VAR.get()
    if not all(key):
        return None
    now = time.monotonic()
    with _ACTOR_CACHE_LOCK:
        hit = _ACTOR_CACHE.get(key)
    if hit is not None:
        ttl = _ACTOR_CACHE_TTL_S if hit[1] is not None else _ACTOR_CACHE_NEGATIVE_TTL_S
        if now - hit[0] < ttl:
            return hit[1]
    try:
        actor = resolver(*key)
    except Exception:
        logger.warning("AI actor resolver failed for tenant=%s", key[0], exc_info=True)
        actor = None
    with _ACTOR_CACHE_LOCK:
        if len(_ACTOR_CACHE) >= _ACTOR_CACHE_MAX:
            _ACTOR_CACHE.clear()
        _ACTOR_CACHE[key] = (now, actor)
    return actor


def get_current_ai_actor() -> Optional[Any]:
    actor = _ACTOR_VAR.get()
    if actor is not None:
        return actor
    return _actor_from_tenant_context()


def unattributed_paid_ai_blocked() -> bool:
    """
    True when a paid AI call with NO identifiable user must be refused.
    Server mode is multi-user and budgets are per user, so an unattributed paid call would
    bypass every budget and never be logged. Set LOCALAI_ALLOW_UNATTRIBUTED_AI=1 to relax.
    """
    if str(os.environ.get("LOCALAI_ALLOW_UNATTRIBUTED_AI", "")).strip().lower() in ("1", "true", "yes", "on"):
        return False
    try:
        from config.settings import is_server_mode

        return bool(is_server_mode())
    except Exception:
        return False


def _assert_budget_admin(actor: Any) -> str:
    role = str(getattr(actor, "role", "") or "").strip().lower()
    if role != "admin":
        raise PermissionError("403 Forbidden: Admin privileges required to manage AI budgets and policies.")
    return str(getattr(actor, "username", "") or "admin")


def get_model_pricing_per_1m(model: str, provider: str = "do_inference") -> Tuple[float, float]:
    prov = (provider or "").strip().lower()
    if prov in _FREE_PROVIDERS:
        return (0.0, 0.0)
    low = (model or "").strip().lower()
    if low in MODEL_PRICING_PER_1M_USD:
        return MODEL_PRICING_PER_1M_USD[low]
    for key, rate in MODEL_PRICING_PER_1M_USD.items():
        if key != "ollama" and (key in low or low in key):
            return rate
    if "70b" in low or "72b" in low:
        return (0.65, 0.65)
    if "8b" in low or "7b" in low or "mini" in low or "flash" in low:
        return (0.20, 0.25)
    return _DEFAULT_PAID_RATE


def estimate_tokens(text_or_chars: Any) -> int:
    if isinstance(text_or_chars, int):
        chars = max(0, text_or_chars)
    else:
        chars = len(str(text_or_chars or ""))
    return max(1, int(round(chars / 4.0))) if chars > 0 else 0


def compute_cost_usd(
    *,
    model: str,
    provider: str,
    input_tokens: int,
    output_tokens: int,
) -> Tuple[float, float, float]:
    """Returns `(cost_usd, unit_in_per_1m, unit_out_per_1m)`."""
    r_in, r_out = get_model_pricing_per_1m(model, provider)
    cost = (max(0, int(input_tokens)) / 1_000_000.0) * r_in + (max(0, int(output_tokens)) / 1_000_000.0) * r_out
    return (round(cost, 6), r_in, r_out)


def estimate_ai_call_cost(
    *,
    model: str,
    provider: str = "do_inference",
    input_chars: int = 1200,
    expected_output_chars: Optional[int] = None,
) -> Dict[str, Any]:
    """Pre-execution cost estimator shown to the user before they accept & run DO AI."""
    in_tok = max(1, estimate_tokens(input_chars))
    out_chars = expected_output_chars if expected_output_chars is not None else int(round(input_chars * 1.15))
    out_tok = max(1, estimate_tokens(out_chars))
    cost_usd, r_in, r_out = compute_cost_usd(
        model=model,
        provider=provider,
        input_tokens=in_tok,
        output_tokens=out_tok,
    )
    return {
        "provider": provider,
        "model": model,
        "estimated_input_tokens": in_tok,
        "estimated_output_tokens": out_tok,
        "estimated_total_tokens": in_tok + out_tok,
        "unit_in_per_1m_usd": r_in,
        "unit_out_per_1m_usd": r_out,
        "estimated_cost_usd": cost_usd,
        "estimated_cost_inr": round(cost_usd * USD_TO_INR_APPROX, 4),
        "is_paid": (provider or "").strip().lower() not in _FREE_PROVIDERS and cost_usd > 0.0,
    }


def format_usd(amount: float) -> str:
    val = float(amount or 0.0)
    if val == 0.0:
        return "$0.00"
    if val < 0.01:
        return f"${val:.4f}"
    return f"${val:.2f}"


class AIUsageLedger:
    """SQLite WAL-backed AI usage ledger & Admin RBAC per-user monthly budget controller."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self._db_path = Path(db_path) if db_path is not None else (get_default_storage_root() / "ai_usage_ledger.db")
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    @property
    def db_path(self) -> Path:
        return self._db_path

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self._db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ai_usage_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    usage_date TEXT NOT NULL,
                    usage_month TEXT NOT NULL,
                    user_id INTEGER DEFAULT 0,
                    username TEXT NOT NULL,
                    user_role TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    action_label TEXT NOT NULL,
                    book_title TEXT DEFAULT '',
                    input_tokens INTEGER NOT NULL DEFAULT 0,
                    output_tokens INTEGER NOT NULL DEFAULT 0,
                    total_tokens INTEGER NOT NULL DEFAULT 0,
                    unit_in_per_1m REAL NOT NULL DEFAULT 0.0,
                    unit_out_per_1m REAL NOT NULL DEFAULT 0.0,
                    cost_usd REAL NOT NULL DEFAULT 0.0,
                    consent_accepted INTEGER NOT NULL DEFAULT 1,
                    latency_ms INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_ai_usage_month ON ai_usage_log(usage_month, username)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_ai_usage_date ON ai_usage_log(usage_date)")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS user_ai_budgets (
                    username TEXT PRIMARY KEY,
                    user_id INTEGER DEFAULT 0,
                    role TEXT NOT NULL DEFAULT 'user',
                    monthly_budget_usd REAL NOT NULL DEFAULT 5.0,
                    allow_paid_do_ai INTEGER NOT NULL DEFAULT 1,
                    require_cost_consent INTEGER NOT NULL DEFAULT 1,
                    updated_by TEXT DEFAULT 'system',
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS global_ai_budget_policy (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    default_user_monthly_budget_usd REAL NOT NULL DEFAULT 5.0,
                    default_admin_monthly_budget_usd REAL NOT NULL DEFAULT 50.0,
                    global_monthly_cap_usd REAL NOT NULL DEFAULT 100.0,
                    enforce_hard_budget_stop INTEGER NOT NULL DEFAULT 1,
                    require_user_cost_consent INTEGER NOT NULL DEFAULT 1,
                    updated_by TEXT DEFAULT 'system',
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ai_budget_reservations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL,
                    usage_month TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    estimated_cost_usd REAL NOT NULL DEFAULT 0.0,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_ai_reservations_month ON ai_budget_reservations(usage_month, username)"
            )
            now = datetime.now(timezone.utc).isoformat()
            conn.execute(
                """
                INSERT OR IGNORE INTO global_ai_budget_policy (
                    id, default_user_monthly_budget_usd, default_admin_monthly_budget_usd,
                    global_monthly_cap_usd, enforce_hard_budget_stop, require_user_cost_consent,
                    updated_by, updated_at
                ) VALUES (1, 5.0, 50.0, 100.0, 1, 1, 'system', ?)
                """,
                (now,),
            )

    # ---- Global & Per-User RBAC Budget Policies ----

    def get_global_policy(self) -> Dict[str, Any]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM global_ai_budget_policy WHERE id = 1").fetchone()
            if not row:
                return {
                    "default_user_monthly_budget_usd": 5.0,
                    "default_admin_monthly_budget_usd": 50.0,
                    "global_monthly_cap_usd": 100.0,
                    "enforce_hard_budget_stop": True,
                    "require_user_cost_consent": True,
                    "updated_by": "system",
                    "updated_at": "",
                }
            return {
                "default_user_monthly_budget_usd": float(row["default_user_monthly_budget_usd"]),
                "default_admin_monthly_budget_usd": float(row["default_admin_monthly_budget_usd"]),
                "global_monthly_cap_usd": float(row["global_monthly_cap_usd"]),
                "enforce_hard_budget_stop": bool(row["enforce_hard_budget_stop"]),
                "require_user_cost_consent": bool(row["require_user_cost_consent"]),
                "updated_by": str(row["updated_by"] or "system"),
                "updated_at": str(row["updated_at"] or ""),
            }

    def set_global_policy(
        self,
        actor: Any,
        *,
        default_user_monthly_budget_usd: float,
        default_admin_monthly_budget_usd: float,
        global_monthly_cap_usd: float,
        enforce_hard_budget_stop: bool,
        require_user_cost_consent: bool,
    ) -> Dict[str, Any]:
        admin_name = _assert_budget_admin(actor)
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE global_ai_budget_policy
                SET default_user_monthly_budget_usd = ?,
                    default_admin_monthly_budget_usd = ?,
                    global_monthly_cap_usd = ?,
                    enforce_hard_budget_stop = ?,
                    require_user_cost_consent = ?,
                    updated_by = ?,
                    updated_at = ?
                WHERE id = 1
                """,
                (
                    max(0.0, float(default_user_monthly_budget_usd)),
                    max(0.0, float(default_admin_monthly_budget_usd)),
                    max(0.0, float(global_monthly_cap_usd)),
                    1 if enforce_hard_budget_stop else 0,
                    1 if require_user_cost_consent else 0,
                    admin_name,
                    now,
                ),
            )
        return self.get_global_policy()

    def get_user_budget(self, username: str, role: str = "user") -> Dict[str, Any]:
        uname = str(username or "anonymous").strip()
        urole = str(role or "user").strip().lower()
        pol = self.get_global_policy()
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM user_ai_budgets WHERE username = ? COLLATE NOCASE", (uname,)).fetchone()
            if row:
                return {
                    "username": str(row["username"]),
                    "user_id": int(row["user_id"] or 0),
                    "role": str(row["role"] or urole),
                    "monthly_budget_usd": float(row["monthly_budget_usd"]),
                    "allow_paid_do_ai": bool(row["allow_paid_do_ai"]),
                    "require_cost_consent": bool(row["require_cost_consent"]) or bool(pol["require_user_cost_consent"]),
                    "is_custom": True,
                    "updated_by": str(row["updated_by"] or ""),
                    "updated_at": str(row["updated_at"] or ""),
                }
        default_limit = (
            pol["default_admin_monthly_budget_usd"]
            if urole == "admin"
            else (0.0 if urole == "clerk" else pol["default_user_monthly_budget_usd"])
        )
        return {
            "username": uname,
            "user_id": 0,
            "role": urole,
            "monthly_budget_usd": float(default_limit),
            "allow_paid_do_ai": urole != "clerk",
            "require_cost_consent": bool(pol["require_user_cost_consent"]),
            "is_custom": False,
            "updated_by": "default_policy",
            "updated_at": "",
        }

    def set_user_budget(
        self,
        actor: Any,
        *,
        username: str,
        monthly_budget_usd: float,
        allow_paid_do_ai: bool = True,
        require_cost_consent: bool = True,
        user_id: int = 0,
        role: str = "user",
    ) -> Dict[str, Any]:
        admin_name = _assert_budget_admin(actor)
        uname = str(username or "").strip()
        if not uname:
            raise ValueError("Username is required.")
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO user_ai_budgets (
                    username, user_id, role, monthly_budget_usd, allow_paid_do_ai,
                    require_cost_consent, updated_by, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(username) DO UPDATE SET
                    user_id = excluded.user_id,
                    role = excluded.role,
                    monthly_budget_usd = excluded.monthly_budget_usd,
                    allow_paid_do_ai = excluded.allow_paid_do_ai,
                    require_cost_consent = excluded.require_cost_consent,
                    updated_by = excluded.updated_by,
                    updated_at = excluded.updated_at
                """,
                (
                    uname,
                    int(user_id or 0),
                    str(role or "user").strip().lower(),
                    max(0.0, float(monthly_budget_usd)),
                    1 if allow_paid_do_ai else 0,
                    1 if require_cost_consent else 0,
                    admin_name,
                    now,
                ),
            )
        return self.get_user_budget(uname, role=role)

    def list_user_budgets(self) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM user_ai_budgets ORDER BY username ASC").fetchall()
            return [
                {
                    "username": str(r["username"]),
                    "user_id": int(r["user_id"] or 0),
                    "role": str(r["role"] or "user"),
                    "monthly_budget_usd": float(r["monthly_budget_usd"]),
                    "allow_paid_do_ai": bool(r["allow_paid_do_ai"]),
                    "require_cost_consent": bool(r["require_cost_consent"]),
                    "updated_by": str(r["updated_by"] or ""),
                    "updated_at": str(r["updated_at"] or ""),
                }
                for r in rows
            ]

    # ---- Strict Pre-Execution Budget & RBAC Enforcement ----

    def get_user_spend(self, username: str, *, target_date: Optional[str] = None, target_month: Optional[str] = None) -> Dict[str, Any]:
        now = datetime.now(timezone.utc)
        d_str = target_date or now.strftime("%Y-%m-%d")
        m_str = target_month or now.strftime("%Y-%m")
        uname = str(username or "anonymous").strip()
        with self._lock, self._connect() as conn:
            d_row = conn.execute(
                "SELECT COALESCE(SUM(cost_usd), 0.0) AS c, COUNT(*) AS n, COALESCE(SUM(total_tokens), 0) AS t "
                "FROM ai_usage_log WHERE username = ? COLLATE NOCASE AND usage_date = ?",
                (uname, d_str),
            ).fetchone()
            m_row = conn.execute(
                "SELECT COALESCE(SUM(cost_usd), 0.0) AS c, COUNT(*) AS n, COALESCE(SUM(total_tokens), 0) AS t "
                "FROM ai_usage_log WHERE username = ? COLLATE NOCASE AND usage_month = ?",
                (uname, m_str),
            ).fetchone()
        return {
            "today_cost_usd": round(float(d_row["c"] or 0.0), 6),
            "today_calls": int(d_row["n"] or 0),
            "today_tokens": int(d_row["t"] or 0),
            "month_cost_usd": round(float(m_row["c"] or 0.0), 6),
            "month_calls": int(m_row["n"] or 0),
            "month_tokens": int(m_row["t"] or 0),
            "usage_date": d_str,
            "usage_month": m_str,
        }

    def _month_sums(self, conn: sqlite3.Connection, username: str, month: str, now_iso: str) -> Dict[str, float]:
        """Settled + still-open reserved spend for the user and the whole org, on `conn`."""
        u_settled = conn.execute(
            "SELECT COALESCE(SUM(cost_usd), 0.0) FROM ai_usage_log WHERE username = ? COLLATE NOCASE AND usage_month = ?",
            (username, month),
        ).fetchone()[0]
        o_settled = conn.execute(
            "SELECT COALESCE(SUM(cost_usd), 0.0) FROM ai_usage_log WHERE usage_month = ?", (month,)
        ).fetchone()[0]
        u_res = conn.execute(
            "SELECT COALESCE(SUM(estimated_cost_usd), 0.0) FROM ai_budget_reservations "
            "WHERE username = ? COLLATE NOCASE AND usage_month = ? AND expires_at > ?",
            (username, month, now_iso),
        ).fetchone()[0]
        o_res = conn.execute(
            "SELECT COALESCE(SUM(estimated_cost_usd), 0.0) FROM ai_budget_reservations "
            "WHERE usage_month = ? AND expires_at > ?",
            (month, now_iso),
        ).fetchone()[0]
        return {
            "user_settled": float(u_settled or 0.0),
            "org_settled": float(o_settled or 0.0),
            "user_reserved": float(u_res or 0.0),
            "org_reserved": float(o_res or 0.0),
        }

    def _evaluate_budget(
        self,
        *,
        username: str,
        provider: str,
        estimated_cost_usd: float,
        pol: Dict[str, Any],
        ub: Dict[str, Any],
        spend: Dict[str, Any],
        sums: Dict[str, float],
    ) -> Dict[str, Any]:
        prov = (provider or "").strip().lower()
        limit = float(ub["monthly_budget_usd"])
        used = float(sums["user_settled"])
        reserved = float(sums["user_reserved"])
        committed = used + reserved
        est = max(0.0, float(estimated_cost_usd or 0.0))
        rem = max(0.0, round(limit - committed, 6))
        pct = round((committed / limit) * 100.0, 1) if limit > 0 else (100.0 if committed > 0 else 0.0)

        base = {
            "allowed": True,
            "reason": "",
            "user_today_spend_usd": spend["today_cost_usd"],
            "user_month_spend_usd": round(used, 6),
            "user_month_reserved_usd": round(reserved, 6),
            "user_monthly_budget_usd": limit,
            "remaining_usd": rem,
            "pct_used": min(100.0, pct),
            "allow_paid_do_ai": bool(ub["allow_paid_do_ai"]),
            "require_cost_consent": bool(ub["require_cost_consent"]),
            "enforce_hard_budget_stop": bool(pol["enforce_hard_budget_stop"]),
            "reservation_id": 0,
        }

        if prov in _FREE_PROVIDERS:
            return base

        if not ub["allow_paid_do_ai"]:
            return {
                **base,
                "allowed": False,
                "reason": f"Admin RBAC policy has disabled paid DigitalOcean AI access for `{username}`.",
            }

        if pol["enforce_hard_budget_stop"]:
            if limit <= 0.0 or (committed + est) > limit:
                return {
                    **base,
                    "allowed": False,
                    "reason": (
                        f"Monthly AI budget limit ({format_usd(limit)}) reached for `{username}` "
                        f"(used {format_usd(committed)}). Contact Admin to increase your monthly budget."
                    ),
                }
            org_cap = float(pol["global_monthly_cap_usd"])
            if org_cap > 0.0:
                org_used = float(sums["org_settled"]) + float(sums["org_reserved"])
                if (org_used + est) > org_cap:
                    return {
                        **base,
                        "allowed": False,
                        "reason": (
                            f"Organization monthly AI budget cap ({format_usd(org_cap)}) reached "
                            f"(used {format_usd(org_used)}). Contact Admin."
                        ),
                    }
        return base

    def check_user_budget_and_policy(
        self,
        *,
        username: str,
        role: str = "user",
        estimated_cost_usd: float = 0.0,
        provider: str = "do_inference",
    ) -> Dict[str, Any]:
        """
        Read-only budget/RBAC check (UI meters, pre-flight messages). Counts open reservations
        but does NOT reserve anything. To actually spend, use `reserve_budget()` so concurrent
        calls cannot all pass against the same stale total.
        """
        uname = str(username or "anonymous").strip()
        pol = self.get_global_policy()
        ub = self.get_user_budget(uname, role=role)
        spend = self.get_user_spend(uname)
        now = datetime.now(timezone.utc)
        with self._lock, self._connect() as conn:
            sums = self._month_sums(conn, uname, spend["usage_month"], now.isoformat())
        return self._evaluate_budget(
            username=uname,
            provider=provider,
            estimated_cost_usd=estimated_cost_usd,
            pol=pol,
            ub=ub,
            spend=spend,
            sums=sums,
        )

    def reserve_budget(
        self,
        *,
        username: str,
        role: str = "user",
        estimated_cost_usd: float = 0.0,
        provider: str = "do_inference",
        ttl_seconds: int = 900,
    ) -> Dict[str, Any]:
        """
        ATOMIC check-and-reserve. Runs under `BEGIN IMMEDIATE` (a cross-process write lock), so two
        concurrent callers see each other's reservations. On success `reservation_id` > 0 holds
        the estimated cost against the user's and the org's budget until it is settled
        (`record_ai_usage(reservation_id=...)`), released (`release_reservation`), or expires.
        Free providers are always allowed and reserve nothing (`reservation_id == 0`).
        """
        uname = str(username or "anonymous").strip()
        prov = (provider or "").strip().lower()
        est = max(0.0, float(estimated_cost_usd or 0.0))
        # Policy/budget/spend reads use their own connections: do them BEFORE taking the write lock.
        pol = self.get_global_policy()
        ub = self.get_user_budget(uname, role=role)
        spend = self.get_user_spend(uname)
        now = datetime.now(timezone.utc)
        now_iso = now.isoformat()
        month = now.strftime("%Y-%m")
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("DELETE FROM ai_budget_reservations WHERE expires_at <= ?", (now_iso,))
            sums = self._month_sums(conn, uname, month, now_iso)
            decision = self._evaluate_budget(
                username=uname,
                provider=prov,
                estimated_cost_usd=est,
                pol=pol,
                ub=ub,
                spend=spend,
                sums=sums,
            )
            if decision["allowed"] and prov not in _FREE_PROVIDERS:
                expires = (now + timedelta(seconds=max(30, int(ttl_seconds)))).isoformat()
                cur = conn.execute(
                    "INSERT INTO ai_budget_reservations "
                    "(username, usage_month, provider, estimated_cost_usd, created_at, expires_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (uname, month, prov, est, now_iso, expires),
                )
                decision["reservation_id"] = int(cur.lastrowid or 0)
        return decision

    def release_reservation(self, reservation_id: int) -> None:
        """Drops a reservation (call failed / produced no billable output). Idempotent."""
        rid = int(reservation_id or 0)
        if rid <= 0:
            return
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM ai_budget_reservations WHERE id = ?", (rid,))

    # ---- Usage Logging & Admin Analytics ----

    def record_ai_usage(
        self,
        *,
        username: str,
        user_role: str = "user",
        user_id: int = 0,
        provider: str,
        model: str,
        action_label: str = "AI Polish",
        book_title: str = "",
        input_tokens: int = 0,
        output_tokens: int = 0,
        consent_accepted: bool = True,
        latency_ms: int = 0,
        reservation_id: int = 0,
    ) -> Dict[str, Any]:
        now = datetime.now(timezone.utc)
        iso_now = now.isoformat()
        d_str = now.strftime("%Y-%m-%d")
        m_str = now.strftime("%Y-%m")
        in_t = max(0, int(input_tokens))
        out_t = max(0, int(output_tokens))
        tot_t = in_t + out_t
        cost_usd, r_in, r_out = compute_cost_usd(
            model=model,
            provider=provider,
            input_tokens=in_t,
            output_tokens=out_t,
        )
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO ai_usage_log (
                    created_at, usage_date, usage_month, user_id, username, user_role,
                    provider, model, action_label, book_title, input_tokens, output_tokens,
                    total_tokens, unit_in_per_1m, unit_out_per_1m, cost_usd,
                    consent_accepted, latency_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    iso_now,
                    d_str,
                    m_str,
                    int(user_id or 0),
                    str(username or "anonymous").strip(),
                    str(user_role or "user").strip().lower(),
                    str(provider or "do_inference").strip(),
                    str(model or "").strip(),
                    str(action_label or "AI Polish").strip()[:80],
                    str(book_title or "").strip()[:120],
                    in_t,
                    out_t,
                    tot_t,
                    r_in,
                    r_out,
                    cost_usd,
                    1 if consent_accepted else 0,
                    max(0, int(latency_ms or 0)),
                ),
            )
            row_id = int(cur.lastrowid or 0)
            if int(reservation_id or 0) > 0:
                # Settle: the real cost row and the release of the estimate commit atomically.
                conn.execute("DELETE FROM ai_budget_reservations WHERE id = ?", (int(reservation_id),))
        return {
            "id": row_id,
            "created_at": iso_now,
            "username": username,
            "provider": provider,
            "model": model,
            "input_tokens": in_t,
            "output_tokens": out_t,
            "total_tokens": tot_t,
            "cost_usd": cost_usd,
        }

    def get_admin_cost_summary(
        self,
        *,
        target_date: Optional[str] = None,
        target_month: Optional[str] = None,
        known_users: Optional[Sequence[Dict[str, Any]]] = None,
        recent_limit: int = 100,
    ) -> Dict[str, Any]:
        """Returns daily & monthly org totals, per-user cost/budget table, per-model table, and recent logs."""
        now = datetime.now(timezone.utc)
        d_str = target_date or now.strftime("%Y-%m-%d")
        m_str = target_month or now.strftime("%Y-%m")
        pol = self.get_global_policy()

        with self._lock, self._connect() as conn:
            day_tot = conn.execute(
                "SELECT COALESCE(SUM(cost_usd), 0.0) AS c, COUNT(*) AS n, COALESCE(SUM(total_tokens), 0) AS t "
                "FROM ai_usage_log WHERE usage_date = ?",
                (d_str,),
            ).fetchone()
            mon_tot = conn.execute(
                "SELECT COALESCE(SUM(cost_usd), 0.0) AS c, COUNT(*) AS n, COALESCE(SUM(total_tokens), 0) AS t "
                "FROM ai_usage_log WHERE usage_month = ?",
                (m_str,),
            ).fetchone()

            day_by_u = {
                str(r["username"]): round(float(r["c"] or 0.0), 6)
                for r in conn.execute(
                    "SELECT username, COALESCE(SUM(cost_usd), 0.0) AS c FROM ai_usage_log WHERE usage_date = ? GROUP BY username",
                    (d_str,),
                ).fetchall()
            }
            mon_by_u = {
                str(r["username"]): {
                    "cost": round(float(r["c"] or 0.0), 6),
                    "calls": int(r["n"] or 0),
                    "tokens": int(r["t"] or 0),
                    "role": str(r["user_role"] or "user"),
                }
                for r in conn.execute(
                    "SELECT username, user_role, COALESCE(SUM(cost_usd), 0.0) AS c, COUNT(*) AS n, "
                    "COALESCE(SUM(total_tokens), 0) AS t FROM ai_usage_log WHERE usage_month = ? GROUP BY username",
                    (m_str,),
                ).fetchall()
            }
            model_rows = conn.execute(
                "SELECT provider, model, COUNT(*) AS n, COALESCE(SUM(total_tokens), 0) AS t, "
                "COALESCE(SUM(cost_usd), 0.0) AS c FROM ai_usage_log WHERE usage_month = ? "
                "GROUP BY provider, model ORDER BY c DESC, n DESC",
                (m_str,),
            ).fetchall()
            recent_rows = conn.execute(
                "SELECT * FROM ai_usage_log ORDER BY id DESC LIMIT ?",
                (max(1, min(500, int(recent_limit))),),
            ).fetchall()

        # Merge all known users + custom budget users + users who incurred usage
        user_roles: Dict[str, str] = {}
        for ku in (known_users or []):
            un = str(ku.get("username") or "").strip()
            if un:
                user_roles[un] = str(ku.get("role") or "user").strip().lower()
        for ub in self.list_user_budgets():
            user_roles.setdefault(ub["username"], ub["role"])
        for un, info in mon_by_u.items():
            user_roles.setdefault(un, info["role"])
        for un in day_by_u.keys():
            user_roles.setdefault(un, "user")

        per_user: List[Dict[str, Any]] = []
        for un in sorted(user_roles.keys()):
            urole = user_roles[un]
            ub = self.get_user_budget(un, role=urole)
            mu = mon_by_u.get(un, {"cost": 0.0, "calls": 0, "tokens": 0})
            m_cost = float(mu["cost"])
            lim = float(ub["monthly_budget_usd"])
            rem = max(0.0, round(lim - m_cost, 6))
            pct = round((m_cost / lim) * 100.0, 1) if lim > 0 else (100.0 if m_cost > 0 else 0.0)
            per_user.append({
                "username": un,
                "role": urole,
                "today_cost_usd": day_by_u.get(un, 0.0),
                "month_cost_usd": m_cost,
                "month_calls": int(mu["calls"]),
                "month_tokens": int(mu["tokens"]),
                "monthly_budget_usd": lim,
                "remaining_usd": rem,
                "pct_used": min(100.0, pct),
                "allow_paid_do_ai": bool(ub["allow_paid_do_ai"]),
            })
        per_user.sort(key=lambda r: (-r["month_cost_usd"], r["username"]))

        per_model = [
            {
                "provider": str(r["provider"]),
                "model": str(r["model"]),
                "calls": int(r["n"] or 0),
                "total_tokens": int(r["t"] or 0),
                "cost_usd": round(float(r["c"] or 0.0), 6),
            }
            for r in model_rows
        ]

        recent_logs = [
            {
                "id": int(r["id"]),
                "created_at": str(r["created_at"]),
                "usage_date": str(r["usage_date"]),
                "username": str(r["username"]),
                "user_role": str(r["user_role"]),
                "provider": str(r["provider"]),
                "model": str(r["model"]),
                "action_label": str(r["action_label"]),
                "book_title": str(r["book_title"] or ""),
                "input_tokens": int(r["input_tokens"] or 0),
                "output_tokens": int(r["output_tokens"] or 0),
                "total_tokens": int(r["total_tokens"] or 0),
                "cost_usd": round(float(r["cost_usd"] or 0.0), 6),
                "consent_accepted": bool(r["consent_accepted"]),
                "latency_ms": int(r["latency_ms"] or 0),
            }
            for r in recent_rows
        ]

        return {
            "usage_date": d_str,
            "usage_month": m_str,
            "today_cost_usd": round(float(day_tot["c"] or 0.0), 6),
            "today_calls": int(day_tot["n"] or 0),
            "today_tokens": int(day_tot["t"] or 0),
            "month_cost_usd": round(float(mon_tot["c"] or 0.0), 6),
            "month_calls": int(mon_tot["n"] or 0),
            "month_tokens": int(mon_tot["t"] or 0),
            "global_policy": pol,
            "per_user": per_user,
            "per_model": per_model,
            "recent_logs": recent_logs,
        }


_DEFAULT_LEDGER: Optional[AIUsageLedger] = None
_LEDGER_LOCK = threading.Lock()


def get_ai_usage_ledger() -> AIUsageLedger:
    global _DEFAULT_LEDGER
    with _LEDGER_LOCK:
        if _DEFAULT_LEDGER is None:
            _DEFAULT_LEDGER = AIUsageLedger()
        return _DEFAULT_LEDGER
