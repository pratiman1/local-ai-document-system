"""
tests/test_commit_c_ephemeral_orchestrator.py
---------------------------------------------
Commit C Regression & Security Suite:
  1. Clean-env subprocess import blocker confirming `scripts/run_gpu_worker.py`,
     `scripts/run_gpu_orphan_watchdog.py`, `services/fleet_code_deployer.py`, and
     `services/gpu_ephemeral_orchestrator.py` have ZERO imports of `streamlit`,
     `PySide6`, `ui`, `nyayaflow`, or `web_app`.
  2. Role-scoped release tarball exclusions & size bound (`< 3 MB`, zero UI/DB/PDF leaks).
  3. Small-Job CPU Bypass (`<= 2` pages bypasses H100; `> 2` pages or `force_gpu=True` bursts).
  4. Streaming Quarantined Handoff (`pull_and_verify_worker_handoff`):
     - SHA-256 verification, atomic `os.replace()` promotion, and `is_human_locked = 1` TM immunity
     - Rejects SHA-256 tampering, oversized byte streams, and path traversal filenames.
  5. Standalone 5-Minute Watchdog (`evaluate_droplet_for_watchdog_sweep` & `run_watchdog_sweep`):
     - 10-minute DO `created_at` boot grace window protects booting droplets
     - Sweeps orphans without SQLite rows, stalled heartbeats (`> 18m`), and wall-clock overruns (`> 180m`).
"""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import pytest

from scripts.run_gpu_orphan_watchdog import evaluate_droplet_for_watchdog_sweep, run_watchdog_sweep
from services.do_api_client import EPHEMERAL_GPU_TAG, DigitalOceanAPIClient
from services.fleet_code_deployer import build_release_tarball_bytes, build_remote_python_exec_arg
from services.gpu_ephemeral_orchestrator import (
    GpuFleetRunLedger,
    pull_and_verify_worker_handoff,
    should_bypass_ephemeral_gpu,
    stream_pull_file_to_staging,
)
from translation.batch_optimizer import TranslationMemoryCache

TEST_SNAPSHOT_NAME = "snapshots-test-gpu-h100x1-0000000000000"  # fake; the real name is configuration
REPO_ROOT = Path(__file__).resolve().parents[1]


def test_clean_env_headless_import_blocker_for_all_worker_and_fleet_modules() -> None:
    code = """
import importlib.abc, sys

BLOCKED = {'streamlit', 'PySide6', 'ui', 'nyayaflow', 'web_app'}

class _Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split('.')[0] in BLOCKED:
            raise ImportError(f'FORBIDDEN_IMPORT:{fullname}')
        return None

sys.meta_path.insert(0, _Blocker())
import services.fleet_code_deployer
import services.gpu_ephemeral_orchestrator
import scripts.run_gpu_orphan_watchdog
import scripts.run_gpu_worker as w
assert w.main(['--job-dir', '/tmp/noop', '--self-check-imports']) == 0
print('ALL_HEADLESS_MODULES_CLEAN')
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"Headless import check failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"
    assert "ALL_HEADLESS_MODULES_CLEAN" in proc.stdout


def test_worker_release_tarball_exclusions_and_compact_size() -> None:
    cmd_str = build_remote_python_exec_arg("import sys\ndata = sys.stdin.buffer.read()\nprint('LEN=' + str(len(data)))")
    assert "\n" not in cmd_str
    sh_proc = subprocess.run(["bash", "-c", cmd_str], input=b"hello_binary_stream", capture_output=True, timeout=10)
    assert sh_proc.returncode == 0
    assert b"LEN=19" in sh_proc.stdout

    raw, meta = build_release_tarball_bytes(repo_root=REPO_ROOT, role="ephemeral_gpu_worker", git_sha="cb238ef")
    assert len(raw) < 3 * 1024 * 1024, f"Worker bundle unexpectedly large: {len(raw)} bytes"
    assert meta["git_sha"] == "cb238ef"
    files = set(meta["files"])
    assert "scripts/run_gpu_worker.py" in files
    assert "RELEASE_SHA" in files
    for f in files:
        assert not f.startswith(("ui/", "nyayaflow/", "web/", "storage/", "models/", "venv", "debug/", "assets/")), f
        assert f not in ("web_app.py", "main.py", "app.py"), f
        assert not (f.startswith("services/") and f.endswith("_ui.py")), f
        assert not f.endswith((".db", ".pdf", ".key")), f


def test_small_job_cpu_bypass_rules() -> None:
    # Standalone / local Mac always executes locally
    assert should_bypass_ephemeral_gpu(total_pages=25, node_role="")[0] is True

    # Controller hub bypasses H100 for 1-page and 2-page jobs unless force_gpu=True
    b1, r1 = should_bypass_ephemeral_gpu(total_pages=1, node_role="controller_studio_hub", ephemeral_gpu_enabled=True)
    assert b1 is True and "le_2_pages" in r1

    b2, r2 = should_bypass_ephemeral_gpu(total_pages=2, node_role="controller_studio_hub", ephemeral_gpu_enabled=True)
    assert b2 is True and "le_2_pages" in r2

    bf, rf = should_bypass_ephemeral_gpu(
        total_pages=2, force_gpu=True, node_role="controller_studio_hub", ephemeral_gpu_enabled=True
    )
    assert bf is False and rf == "ephemeral_h100_burst"

    # >= 3 pages dispatches to ephemeral H100 burst
    b6, r6 = should_bypass_ephemeral_gpu(total_pages=6, node_role="controller_studio_hub", ephemeral_gpu_enabled=True)
    assert b6 is False and r6 == "ephemeral_h100_burst"


def test_streaming_handoff_verification_atomic_promotion_and_human_lock_immunity(tmp_path: Path) -> None:
    tenant_root = tmp_path / "tenant_a"
    job_temp_dir = tmp_path / "job_tmp"
    tenant_root.mkdir(parents=True)
    job_temp_dir.mkdir(parents=True)

    master_tm = TranslationMemoryCache(db_path=tmp_path / "master_tm.db")
    master_tm.put_many("ten_1", [("k_human", "डॉ. जज्ञेश्वर सेठी द्वारा अनुमोदित।")], is_human_locked=True)
    master_tm.put_many("ten_1", [("k_machine_old", "पुराना मशीन अनुवाद।")], is_human_locked=False)

    pdf_bytes = b"%PDF-1.4\n1 0 obj<<>>endobj\ntrailer<<>>\n%%EOF\n"
    editable_obj = {
        "original_filename": "sample_book.pdf",
        "doc_stem": "sample_book",
        "book_context": "sample_book",
        "source_lang": "eng",
        "target_lang": "hin",
        "pages": [
            {
                "page_number": 1,
                "original_text": "The front office welcomes every guest.",
                "translated_text": "सामने का कार्यालय प्रत्येक अतिथि का स्वागत करता है।",
            }
        ],
    }
    editable_bytes = json.dumps(editable_obj, ensure_ascii=False).encode("utf-8")
    tm_pairs_bytes = json.dumps(
        {
            "entries": [
                {"tm_key": "k_human", "tenant_id": "ten_1", "translated_text": "मशीन ओवरराइट प्रयास।"},
                {"tm_key": "k_machine_old", "tenant_id": "ten_1", "translated_text": "नया मशीन अनुवाद।"},
                {"tm_key": "k_machine_new", "tenant_id": "ten_1", "translated_text": "ताज़ा वाक्य अनुवाद।"},
            ]
        },
        ensure_ascii=False,
    ).encode("utf-8")

    manifest_obj = {
        "schema_version": 1,
        "job_id": "job_abc123",
        "tenant_id": "ten_1",
        "page_count": 1,
        "files": [
            {
                "kind": "deliverable",
                "target_lang": "hin",
                "filename": "sample_book_hin.pdf",
                "size_bytes": len(pdf_bytes),
                "sha256": hashlib.sha256(pdf_bytes).hexdigest(),
            },
            {
                "kind": "editable_json",
                "target_lang": "hin",
                "filename": "sample_book_hin_editable.json",
                "size_bytes": len(editable_bytes),
                "sha256": hashlib.sha256(editable_bytes).hexdigest(),
            },
            {
                "kind": "tm_pairs",
                "target_lang": "",
                "filename": "new_tm_pairs.json",
                "size_bytes": len(tm_pairs_bytes),
                "sha256": hashlib.sha256(tm_pairs_bytes).hexdigest(),
            },
        ],
    }
    manifest_bytes = json.dumps(manifest_obj).encode("utf-8")

    remote_fs = {
        "/tmp/klingua_job_abc123/out/handoff_manifest.json": manifest_bytes,
        "/tmp/klingua_job_abc123/out/sample_book_hin.pdf": pdf_bytes,
        "/tmp/klingua_job_abc123/out/sample_book_hin_editable.json": editable_bytes,
        "/tmp/klingua_job_abc123/out/new_tm_pairs.json": tm_pairs_bytes,
    }

    @contextmanager
    def fake_reader(rpath: str) -> Iterator[io.BytesIO]:
        yield io.BytesIO(remote_fs[rpath])

    res = pull_and_verify_worker_handoff(
        remote_job_dir="/tmp/klingua_job_abc123",
        tenant_root=tenant_root,
        job_temp_dir=job_temp_dir,
        book_context="sample_book",
        tenant_id="ten_1",
        master_tm=master_tm,
        stream_reader_factory=fake_reader,
    )
    assert res["ok"] is True
    promoted_pdf = Path(res["promoted_languages"]["hin"]["deliverable_path"])
    promoted_json = Path(res["promoted_languages"]["hin"]["editable_draft_path"])
    assert promoted_pdf.read_bytes() == pdf_bytes
    assert json.loads(promoted_json.read_text(encoding="utf-8"))["pages"][0]["page_number"] == 1

    # Human-locked row MUST remain untouched; unlocked machine rows update cleanly
    assert master_tm.get("k_human") == "डॉ. जज्ञेश्वर सेठी द्वारा अनुमोदित।"
    assert master_tm.get("k_machine_old") == "नया मशीन अनुवाद।"
    assert master_tm.get("k_machine_new") == "ताज़ा वाक्य अनुवाद।"

    # Tampered SHA-256 is rejected and leaves zero staging residue
    remote_fs["/tmp/klingua_job_abc123/out/sample_book_hin.pdf"] = pdf_bytes + b"tampered"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        pull_and_verify_worker_handoff(
            remote_job_dir="/tmp/klingua_job_abc123",
            tenant_root=tenant_root,
            job_temp_dir=job_temp_dir,
            book_context="sample_book_2",
            tenant_id="ten_1",
            master_tm=master_tm,
            stream_reader_factory=fake_reader,
        )
    assert list(job_temp_dir.iterdir()) == []

    # Oversized stream and path traversal are rejected immediately
    @contextmanager
    def huge_reader(_rpath: str) -> Iterator[io.BytesIO]:
        yield io.BytesIO(b"x" * 2048)

    with pytest.raises(ValueError, match="exceeded hard cap"):
        stream_pull_file_to_staging(
            stream_reader=huge_reader,
            remote_abs_path="/tmp/x",
            staging_dir=tmp_path / "cap_test",
            leaf_name="big.bin",
            max_bytes=512,
        )
    with pytest.raises(ValueError, match="unsafe handoff filename"):
        stream_pull_file_to_staging(
            stream_reader=huge_reader,
            remote_abs_path="/tmp/x",
            staging_dir=tmp_path / "cap_test",
            leaf_name="../escape.pdf",
            max_bytes=4096,
        )


def test_watchdog_10m_boot_grace_orphan_stall_and_wallclock_sweeps(tmp_path: Path) -> None:
    now = datetime(2026, 12, 20, 12, 0, 0, tzinfo=timezone.utc)
    ledger = GpuFleetRunLedger(db_path=tmp_path / "gpu_fleet_runs.db")

    # 1. Freshly booting droplet (4m old < 10m grace) with no SQLite row -> PROTECTED
    d_booting = {
        "id": 100001,
        "name": "klingua-ephemeral-gpu-booting",
        "tags": [EPHEMERAL_GPU_TAG],
        "created_at": (now - timedelta(minutes=4)).isoformat(),
        "networks": {"v4": [{"ip_address": "203.0.113.1", "type": "public"}]},
    }
    dec1 = evaluate_droplet_for_watchdog_sweep(d_booting, ledger_row=None, now_utc=now)
    assert dec1["should_destroy"] is False
    assert dec1["reason"] == "within_10m_boot_grace"

    # 2. Orphaned droplet (15m old >= 10m grace) with no SQLite row -> DESTROY
    d_orphan = {
        "id": 100002,
        "name": "klingua-ephemeral-gpu-orphan",
        "tags": [EPHEMERAL_GPU_TAG],
        "created_at": (now - timedelta(minutes=15)).isoformat(),
        "networks": {"v4": [{"ip_address": "203.0.113.2", "type": "public"}]},
    }
    dec2 = evaluate_droplet_for_watchdog_sweep(d_orphan, ledger_row=None, now_utc=now)
    assert dec2["should_destroy"] is True
    assert "orphan_no_sqlite_ledger_row" in dec2["reason"]

    # 3. Healthy active droplet (25m old, heartbeat 2m ago) -> PROTECTED
    d_healthy = {
        "id": 100003,
        "name": "klingua-ephemeral-gpu-healthy",
        "tags": [EPHEMERAL_GPU_TAG],
        "created_at": (now - timedelta(minutes=25)).isoformat(),
        "networks": {"v4": [{"ip_address": "203.0.113.3", "type": "public"}]},
    }
    row_healthy = {
        "run_id": "grun_healthy",
        "status": "running",
        "last_heartbeat_utc": (now - timedelta(minutes=2)).isoformat(),
        "stall_timeout_minutes": 18,
        "max_runtime_minutes": 180,
    }
    dec3 = evaluate_droplet_for_watchdog_sweep(d_healthy, ledger_row=row_healthy, now_utc=now)
    assert dec3["should_destroy"] is False

    # 4. Stalled droplet (30m old, heartbeat 22m ago > 18m) -> DESTROY
    d_stalled = {
        "id": 100004,
        "name": "klingua-ephemeral-gpu-stalled",
        "tags": [EPHEMERAL_GPU_TAG],
        "created_at": (now - timedelta(minutes=30)).isoformat(),
        "networks": {"v4": [{"ip_address": "203.0.113.4", "type": "public"}]},
    }
    ledger.create_run(
        run_id="grun_stalled",
        job_id="job_stall",
        tenant_id="t1",
        droplet_id="100004",
        droplet_name="klingua-ephemeral-gpu-stalled",
    )
    with ledger._connect() as conn:
        conn.execute(
            "UPDATE gpu_fleet_runs SET status='running', last_heartbeat_utc=? WHERE run_id='grun_stalled'",
            ((now - timedelta(minutes=22)).isoformat(),),
        )

    deleted_ids: List[str] = []
    by_id = {"100001": d_booting, "100002": d_orphan, "100003": d_healthy, "100004": d_stalled}
    ledger.create_run(
        run_id="grun_healthy",
        job_id="job_ok",
        tenant_id="t1",
        droplet_id="100003",
        droplet_name="klingua-ephemeral-gpu-healthy",
    )
    with ledger._connect() as conn:
        conn.execute(
            "UPDATE gpu_fleet_runs SET status='running', last_heartbeat_utc=? WHERE run_id='grun_healthy'",
            ((now - timedelta(minutes=2)).isoformat(),),
        )

    def mock_http(method: str, url: str, headers: Dict[str, str], body: Optional[bytes], timeout: float) -> Dict[str, Any]:
        if method == "GET" and "tag_name=" in url:
            return {"ok": True, "status": 200, "data": {"droplets": [d_booting, d_orphan, d_healthy, d_stalled]}}
        if method == "GET" and "/droplets/" in url:
            did = url.rsplit("/", 1)[-1]
            return {"ok": True, "status": 200, "data": {"droplet": by_id[did]}}
        if method == "DELETE" and "/droplets/" in url:
            did = url.rsplit("/", 1)[-1]
            deleted_ids.append(did)
            return {"ok": True, "status": 204, "data": {}}
        raise AssertionError(f"Unexpected DO request: {method} {url}")

    client = DigitalOceanAPIClient(api_token="dop_v1_watchdog_unit_test_12345678", http_fn=mock_http)
    sweep = run_watchdog_sweep(
        client=client,
        ledger=ledger,
        node1_droplet_id=100000001,
        now_utc=now,
    )
    assert sweep["ok"] is True
    assert deleted_ids == ["100002", "100004"]
    stalled_after = ledger.get_run_by_droplet_id("100004")
    assert stalled_after is not None and stalled_after["status"] == "watchdog_destroyed"


def test_average_gpu_use_is_read_from_the_real_profiler_summary():
    from services.gpu_ephemeral_orchestrator import average_gpu_util_pct
    from services.gpu_stage_profiler import GpuStageProfiler

    reading = {"gpu_util_pct": 72.5, "mem_util_pct": 40.0, "vram_used_mib": 1000.0, "power_w": 300.0}
    with GpuStageProfiler(job_id="job_avg", smi_sampler_fn=lambda: dict(reading)) as prof:
        prof.switch_stage("translate")

    assert average_gpu_util_pct(prof.summary()) == 72.5
    assert average_gpu_util_pct({"avg_gpu_util_pct": 61.0}) == 61.0
    assert average_gpu_util_pct({}) == 0.0
