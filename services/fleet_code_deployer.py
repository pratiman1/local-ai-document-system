"""
services/fleet_code_deployer.py
-------------------------------
Commit C: Versioned `releases/<git_sha>/` + Atomic `current` Symlink Code Deployer
for Ephemeral H100 GPU Workers (`Node 2`) and Dedicated NyayaFlow Servers (`Node 3`).

Security & Isolation Invariants:
  1. Role-Scoped Bundle Isolation:
     - `ephemeral_gpu_worker` bundles EXCLUDE `web_app.py`, `main.py`, `app.py`, `ui/*`,
       `web/*`, `services/*_ui.py`, `nyayaflow/*`, `invoiceflow/*`, `uttarlipi_web/*`,
       `storage/*`, `models/*`, `venv*`, `.git/*`, and `tests/*`.
     - `nyayaflow_dedicated` bundles EXCLUDE `main.py`, `ui/*`, `storage/*`, `models/*`,
       `venv*`, and `.git/*`.
  2. Snapshot Non-Mutation on Node 2:
     - Deploys into `/opt/klingua-worker/releases/<git_sha>/` with atomic `os.replace()`
       on `/opt/klingua-worker/current` and symlinks `/opt/klingua-worker/shared/{models,venv}`
       to `/root/local-ai-document-system/{models,venv}`, leaving the snapshot's flat checkout
       and stale `storage/` untouched.
  3. Encrypted SSH Transport (`shell=False`):
     - Uses explicit `subprocess.run([...], shell=False)` argv lists with Ed25519 key auth,
       `BatchMode=yes`, `IdentitiesOnly=yes`, and isolated per-droplet `UserKnownHostsFile`.

100% pure-Python stdlib — zero PySide6, zero `ui/`, zero `streamlit` imports.
"""

from __future__ import annotations

import ast
import base64
import hashlib
import io
import json
import os
import re
import subprocess
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_SHA_RE = re.compile(r"^[a-fA-F0-9]{7,40}$")
_HOST_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{1,120}$")
_SAFE_ABS_PATH_RE = re.compile(r"^/[a-zA-Z0-9._/-]{2,160}$")

COMMON_EXCLUDED_TOP_DIRS = frozenset({
    ".git",
    ".github",
    ".pytest_cache",
    "__pycache__",
    "storage",
    "models",
    "venv",
    "venv_yanfu",
    "logs",
    "artifacts",
    "exports",
    "uploads",
    "ui",
    "docs",
    "debug",
    "benchmarks",
    "samples",
    "tmp",
})

GPU_WORKER_EXCLUDED_TOP_DIRS = COMMON_EXCLUDED_TOP_DIRS | frozenset({
    "assets",
    "web",
    "nyayaflow",
    "invoiceflow",
    "uttarlipi_web",
    "tests",
    "tools",
})

GPU_WORKER_EXCLUDED_TOP_FILES = frozenset({
    "web_app.py",
    "main.py",
    "app.py",
    "docker-compose.yml",
})

NYAYAFLOW_EXCLUDED_TOP_FILES = frozenset({
    "main.py",
})


def resolve_local_git_sha(repo_root: Path) -> str:
    """Resolves the 7-char short Git SHA from `RELEASE_SHA` or `git rev-parse --short=7 HEAD`."""
    rel_file = Path(repo_root) / "RELEASE_SHA"
    if rel_file.is_file():
        val = rel_file.read_text(encoding="utf-8").strip()
        if _SHA_RE.match(val):
            return val[:12]
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--short=7", "HEAD"],
            text=True,
            timeout=5,
        ).strip()
        if _SHA_RE.match(out):
            return out
    except (OSError, subprocess.SubprocessError):
        return "0000000"
    return "0000000"


def should_include_in_bundle(rel_posix: str, *, role: str) -> bool:
    """Determines whether `rel_posix` (relative to repo root) belongs in the role's release tarball."""
    clean = rel_posix.strip().lstrip("./")
    if not clean:
        return False
    parts = clean.split("/")
    top = parts[0]

    # Exclude hidden/cache/compiled/secret files everywhere
    for seg in parts:
        if seg in ("__pycache__", ".DS_Store", ".pytest_cache") or seg.startswith(".env"):
            return False
    leaf = parts[-1]
    if leaf.endswith((".pyc", ".pyo", ".db", ".db-wal", ".db-shm", ".key", ".pem", ".pdf", ".whl", ".tar.gz")):
        return False
    if role == "nyayaflow_dedicated" and leaf == "ArialUnicode.ttf":
        return False

    if role == "ephemeral_gpu_worker":
        if top in GPU_WORKER_EXCLUDED_TOP_DIRS:
            return False
        if len(parts) == 1 and top in GPU_WORKER_EXCLUDED_TOP_FILES:
            return False
        if top == "services" and leaf.endswith("_ui.py"):
            return False
        if top == "scripts" and leaf not in ("run_gpu_worker.py", "__init__.py"):
            return False
        return True

    if role == "nyayaflow_dedicated":
        if top in COMMON_EXCLUDED_TOP_DIRS or top in ("tests", "tools"):
            return False
        if len(parts) == 1 and top in NYAYAFLOW_EXCLUDED_TOP_FILES:
            return False
        return True

    # controller_studio_hub
    if top in COMMON_EXCLUDED_TOP_DIRS:
        return False
    if len(parts) == 1 and top == "main.py":
        return False
    return True


GPU_WORKER_ENTRY_POINT = "scripts/run_gpu_worker.py"


def _local_module_file(root: Path, dotted: str) -> Optional[Path]:
    base = root.joinpath(*dotted.split("."))
    for candidate in (base.with_suffix(".py"), base / "__init__.py"):
        if candidate.is_file():
            return candidate
    return None


def gpu_worker_modules(root: Path) -> Optional[set]:
    """
    The repository's `.py` files the GPU worker can import, found by following every import
    statement from its entry point, including those inside functions. Returns None when
    the entry point is missing, so that nothing is left out by guesswork.
    """
    entry = root / GPU_WORKER_ENTRY_POINT
    if not entry.is_file():
        return None
    seen: set = set()
    pending = [entry]
    while pending:
        path = pending.pop()
        rel = path.relative_to(root).as_posix()
        if rel in seen:
            continue
        seen.add(rel)
        package = rel.split("/")[:-1]
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
            names: List[str] = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                prefix = package[: len(package) - node.level + 1] if node.level else []
                module = ".".join(prefix + ([node.module] if node.module else []))
                names = [module] + [f"{module}.{alias.name}" for alias in node.names] if module else []
            for name in names:
                parts = name.split(".")
                for depth in range(1, len(parts) + 1):
                    found = _local_module_file(root, ".".join(parts[:depth]))
                    if found is not None:
                        pending.append(found)
    return seen


def build_release_tarball_bytes(
    *,
    repo_root: Path,
    role: str = "ephemeral_gpu_worker",
    git_sha: str = "",
) -> Tuple[bytes, Dict[str, Any]]:
    """
    Builds an in-memory gzipped release tarball for `role`, returning `(tar_gz_bytes, metadata)`.
    """
    if role not in ("ephemeral_gpu_worker", "nyayaflow_dedicated", "controller_studio_hub"):
        raise ValueError(f"Unsupported deployment role: {role!r}")

    root = Path(repo_root).resolve()
    sha = (git_sha or resolve_local_git_sha(root)).strip()
    if not _SHA_RE.match(sha):
        raise ValueError(f"Invalid git_sha {sha!r}")

    worker_modules = gpu_worker_modules(root) if role == "ephemeral_gpu_worker" else None

    included_files: List[str] = []
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            dp = Path(dirpath)
            rel_dir = "" if dp == root else dp.relative_to(root).as_posix()
            # Prune excluded top-level directories early so os.walk never traverses 23 GB models/venv/storage
            if not rel_dir:
                excl = (
                    GPU_WORKER_EXCLUDED_TOP_DIRS
                    if role == "ephemeral_gpu_worker"
                    else COMMON_EXCLUDED_TOP_DIRS
                )
                dirnames[:] = sorted([d for d in dirnames if d not in excl and not d.startswith(".")])
            else:
                dirnames[:] = sorted([d for d in dirnames if d != "__pycache__" and not d.startswith(".")])

            for fn in sorted(filenames):
                full_p = dp / fn
                if full_p.is_symlink() or not full_p.is_file():
                    continue
                rel_p = full_p.relative_to(root).as_posix()
                if not should_include_in_bundle(rel_p, role=role):
                    continue
                if worker_modules is not None:
                    unused_code = rel_p.endswith(".py") and rel_p not in worker_modules
                    repo_paperwork = rel_p.startswith(".git") or rel_p.endswith(".md")
                    if unused_code or repo_paperwork:
                        continue
                data = full_p.read_bytes()
                ti = tarfile.TarInfo(name=rel_p)
                ti.size = len(data)
                ti.mode = 0o755 if rel_p.startswith("scripts/") and rel_p.endswith(".py") else 0o644
                ti.mtime = 1700000000
                tf.addfile(ti, io.BytesIO(data))
                included_files.append(rel_p)

        sha_bytes = (sha + "\n").encode("utf-8")
        sha_ti = tarfile.TarInfo(name="RELEASE_SHA")
        sha_ti.size = len(sha_bytes)
        sha_ti.mode = 0o644
        sha_ti.mtime = 1700000000
        tf.addfile(sha_ti, io.BytesIO(sha_bytes))
        included_files.append("RELEASE_SHA")

    raw_tar = buf.getvalue()
    digest = hashlib.sha256(raw_tar).hexdigest()
    return raw_tar, {
        "role": role,
        "git_sha": sha,
        "file_count": len(included_files),
        "size_bytes": len(raw_tar),
        "sha256": digest,
        "files": included_files,
    }


# The controller's own key lives in the home of whoever runs the app (/root, or the service user's home
# after the non-root migration). The remote side of the connection is unaffected.
DEFAULT_FLEET_SSH_KEY = str(Path.home() / ".ssh" / "id_ed25519_klingua_fleet")


def build_ssh_base_argv(
    *,
    host: str,
    ssh_key_path: str,
    known_hosts_file: Path,
    user: str = "root",
    port: int = 22,
    connect_timeout: int = 10,
) -> List[str]:
    """Builds a strict `shell=False` OpenSSH argument prefix with isolated host-key verification."""
    clean_host = (host or "").strip()
    if not _HOST_RE.match(clean_host):
        raise ValueError(f"Invalid SSH host: {clean_host!r}")
    return [
        "ssh",
        "-p",
        str(int(port)),
        "-i",
        str(ssh_key_path),
        "-o",
        "BatchMode=yes",
        "-o",
        "IdentitiesOnly=yes",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        f"UserKnownHostsFile={known_hosts_file}",
        "-o",
        f"ConnectTimeout={max(3, int(connect_timeout))}",
        "-o",
        "ServerAliveInterval=15",
        "-o",
        "ServerAliveCountMax=3",
        f"{user}@{clean_host}",
    ]


def build_remote_python_exec_arg(python_source: str, *, python_bin: str = "python3") -> str:
    """
    Encodes a multiline Python script as pure base64 so OpenSSH's remote login-shell
    argument concatenation never splits on newlines, quotes, or shell metacharacters,
    while preserving binary `sys.stdin.buffer` streaming untouched.
    """
    b64 = base64.b64encode(python_source.encode("utf-8")).decode("ascii")
    return f"{python_bin} -c \"import base64; exec(base64.b64decode('{b64}').decode('utf-8'))\""


def deploy_worker_release_over_ssh(
    *,
    repo_root: Path,
    host: str,
    ssh_key_path: str,
    known_hosts_file: Path,
    role: str = "ephemeral_gpu_worker",
    git_sha: str = "",
    remote_base: str = "/opt/klingua-worker",
    snapshot_repo_root: str = "/root/local-ai-document-system",
    timeout_seconds: float = 90.0,
) -> Dict[str, Any]:
    """
    Streams a headless release bundle over encrypted SSH into `<remote_base>/releases/<sha>/`,
    links `shared/{models,venv}` to the snapshot's pre-baked directories (never mutating the
    snapshot checkout or reading its stale `storage/`), stops any UI services on ephemeral
    GPU nodes, and atomically flips `<remote_base>/current` via `os.replace()`.
    """
    if not _SAFE_ABS_PATH_RE.match(remote_base) or ".." in remote_base:
        raise ValueError(f"Unsafe remote_base path: {remote_base!r}")
    if not _SAFE_ABS_PATH_RE.match(snapshot_repo_root) or ".." in snapshot_repo_root:
        raise ValueError(f"Unsafe snapshot_repo_root path: {snapshot_repo_root!r}")

    t0 = time.monotonic()
    tar_bytes, meta = build_release_tarball_bytes(repo_root=repo_root, role=role, git_sha=git_sha)
    sha = meta["git_sha"]
    expected_sha256 = meta["sha256"]

    remote_py = f"""
import base64
import hashlib, io, json, os, shutil, subprocess, sys, tarfile
from pathlib import Path

raw = sys.stdin.buffer.read()
actual = hashlib.sha256(raw).hexdigest()
if actual != {expected_sha256!r}:
    raise RuntimeError(f"Release tarball SHA-256 mismatch: expected {expected_sha256!r}, got {{actual}}")

role = {role!r}
base = Path({remote_base!r})
snap_root = Path({snapshot_repo_root!r})
sha = {sha!r}

if role == "ephemeral_gpu_worker":
    subprocess.run(["systemctl", "stop", "localai-streamlit", "localai-health"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

shared = base / "shared"
releases = base / "releases"
shared.mkdir(parents=True, exist_ok=True)
releases.mkdir(parents=True, exist_ok=True)

for s_name in ("models", "venv", "assets"):
    link_p = shared / s_name
    target_p = snap_root / s_name
    if target_p.exists() and not link_p.exists():
        os.symlink(str(target_p), str(link_p))

rel_tmp = releases / f".{{sha}}.tmp.{{os.getpid()}}"
rel_final = releases / sha
if rel_tmp.exists():
    shutil.rmtree(rel_tmp)
rel_tmp.mkdir(parents=True, exist_ok=True)

with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
    for member in tf.getmembers():
        m_name = member.name.lstrip("/")
        if not m_name or ".." in m_name.split("/") or member.issym() or member.islnk():
            raise RuntimeError(f"Unsafe tar member rejected: {{member.name!r}}")
        dest = (rel_tmp / m_name).resolve()
        if not str(dest).startswith(str(rel_tmp.resolve()) + os.sep):
            raise RuntimeError(f"Tar path escape rejected: {{member.name!r}}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        extracted = tf.extractfile(member)
        if extracted is not None:
            dest.write_bytes(extracted.read())
            os.chmod(dest, member.mode & 0o777)

for s_name in ("models", "venv", "assets"):
    if (shared / s_name).exists() and not (rel_tmp / s_name).exists():
        os.symlink(f"../../shared/{{s_name}}", str(rel_tmp / s_name))

if rel_final.exists():
    shutil.rmtree(rel_final)
os.replace(rel_tmp, rel_final)

cur_tmp = base / f".current.tmp.{{os.getpid()}}"
if cur_tmp.exists() or cur_tmp.is_symlink():
    cur_tmp.unlink()
os.symlink(f"releases/{{sha}}", str(cur_tmp))
os.replace(cur_tmp, base / "current")

print(json.dumps({{
    "ok": True,
    "remote_base": str(base),
    "release_dir": str(rel_final),
    "current_target": os.readlink(base / "current"),
    "sha256_verified": actual,
}}))
"""

    ssh_cmd = build_ssh_base_argv(
        host=host,
        ssh_key_path=ssh_key_path,
        known_hosts_file=known_hosts_file,
    ) + [build_remote_python_exec_arg(remote_py)]

    proc = subprocess.run(
        ssh_cmd,
        input=tar_bytes,
        capture_output=True,
        timeout=max(15.0, float(timeout_seconds)),
        shell=False,
    )
    if proc.returncode != 0:
        err_txt = (proc.stderr or proc.stdout or b"").decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"SSH release deploy failed (rc={proc.returncode}): {err_txt[-500:]}")

    out_txt = (proc.stdout or b"").decode("utf-8", errors="replace").strip().splitlines()
    remote_res = json.loads(out_txt[-1]) if out_txt else {"ok": True}
    remote_res["elapsed_seconds"] = round(time.monotonic() - t0, 3)
    remote_res["bundle_size_bytes"] = meta["size_bytes"]
    remote_res["bundle_file_count"] = meta["file_count"]
    remote_res["git_sha"] = sha
    return remote_res
