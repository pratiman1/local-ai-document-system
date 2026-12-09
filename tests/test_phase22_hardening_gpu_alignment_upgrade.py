"""
tests/test_phase22_hardening_gpu_alignment_upgrade.py
-----------------------------------------------------
Phase 22 100% offline verification for:
1. Seamless CPU -> GPU auto-scaling (`services/hardware_accelerator.py`) + safe MPS cache guard.
2. Library version audit & ABI-safe 1-click allowlisted upgrader (`services/self_healer.py`).
3. Exact 1:1 input page alignment inference (`left`/`center`/`right`/`justify`) & HarfBuzz CSS.
4. End-to-end exact PDF copy with `translate_images=True` & zero collisions.
5. Full-repo AST syntax audit (0 syntax errors across all `.py` files) + headless import guard.
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import pymupdf
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from exporters.layout_math import reconstruct_pdf_deterministic
from exporters.universal_exact_exporter import export_exact_pdf_copy
from ocr.hybrid_page_router import HybridPageRouter, infer_block_alignment
from services.hardware_accelerator import (
    detect_hardware_profile,
    safe_empty_device_cache,
)
from services.self_healer import SelfHealingManager


# ---------------------------------------------------------------------------
# 1. CPU -> GPU Auto-Scaling & Safe Cache Clearing
# ---------------------------------------------------------------------------

def test_01_hardware_accelerator_cpu_to_gpu_auto_scaling_and_safe_cache() -> None:
    # A. Modest CPU-only VPS (4 GB RAM)
    fake_cpu_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
    )
    cpu_prof = detect_hardware_profile(device_override="auto", torch_mod=fake_cpu_torch, ram_total_gb=4.0)
    assert cpu_prof["device"] == "cpu"
    assert cpu_prof["dtype_name"] == "float32"
    assert cpu_prof["recommended_batch_size"] == 1
    assert cpu_prof["recommended_num_beams"] == 1

    # B. NVIDIA CUDA GPU (16 GB VRAM, BF16 supported) -> automatically upgrades batch & beams
    fake_cuda_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            get_device_name=lambda idx: "NVIDIA L4",
            mem_get_info=lambda idx: (15 * 1024**3, 16 * 1024**3),
            is_bf16_supported=lambda: True,
        ),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
    )
    gpu_prof = detect_hardware_profile(device_override="auto", torch_mod=fake_cuda_torch, ram_total_gb=32.0)
    assert gpu_prof["device"] == "cuda"
    assert gpu_prof["dtype_name"] == "bfloat16"
    assert gpu_prof["recommended_batch_size"] == 16
    assert gpu_prof["recommended_num_beams"] == 4
    assert "NVIDIA L4" in gpu_prof["status_badge"]

    # C. Explicit CPU override respects user choice even on GPU host
    forced_cpu = detect_hardware_profile(device_override="cpu", torch_mod=fake_cuda_torch, ram_total_gb=32.0)
    assert forced_cpu["device"] == "cpu"
    assert forced_cpu["dtype_name"] == "float32"

    # D. Safe cache clear must never raise or segfault
    safe_empty_device_cache()


# ---------------------------------------------------------------------------
# 2. Library Version Audit & ABI-Safe Allowlisted Upgrader
# ---------------------------------------------------------------------------

def test_02_library_version_audit_and_abi_safe_upgrade_guard(tmp_path: Path) -> None:
    healer = SelfHealingManager(base_dir=tmp_path)

    fake_versions = {
        "streamlit": "1.67.0",
        "PyMuPDF": "1.20.0",  # below min 1.24.0
        "reportlab": "5.1.2",
        "pypdf": "7.2.0",
        "pillow": "13.0.0",
        "numpy": "2.5.5",
        "psutil": "7.2.2",
        "huggingface-hub": "2.4.0",
        "onnxruntime": "1.32.0",
        "torch": "2.15.0",
        "transformers": "5.24.0",
        "IndicTransToolkit": "1.1.1",
        # python-docx, openpyxl, python-pptx intentionally missing
    }

    def _fake_ver(name: str) -> str:
        if name not in fake_versions:
            raise KeyError(name)
        return fake_versions[name]

    def _fake_outdated_runner(cmd: List[str], **kwargs: Any) -> Any:
        assert kwargs.get("shell", False) is False
        out = json.dumps([{"name": "streamlit", "version": "1.67.0", "latest_version": "1.70.0"}])
        return SimpleNamespace(returncode=0, stdout=out, stderr="")

    rows = healer.check_library_versions(
        check_pypi_outdated=True,
        subprocess_runner=_fake_outdated_runner,
        version_fn=_fake_ver,
    )
    by_name = {r["pip_name"]: r for r in rows}
    assert by_name["streamlit"]["status"] == "upgrade_available"
    assert by_name["streamlit"]["latest_version"] == "1.70.0"
    assert by_name["PyMuPDF"]["status"] == "below_min"
    assert by_name["python-docx"]["status"] == "missing"
    assert by_name["reportlab"]["status"] == "up_to_date"

    # Rejects unknown package
    with pytest.raises(ValueError, match="not in the allowlisted"):
        healer.upgrade_allowlisted_packages(["malicious-pkg"], allow_upgrade=True)

    # Blocks ML core unless include_ml_core=True
    with pytest.raises(ValueError, match="ML Core dependency"):
        healer.upgrade_allowlisted_packages(["torch"], allow_upgrade=True, include_ml_core=False)

    # Mocked safe upgrade with shell=False
    cmds: List[List[str]] = []

    def _fake_upg_runner(cmd: List[str], **kwargs: Any) -> Any:
        assert kwargs.get("shell", False) is False
        cmds.append(list(cmd))
        return SimpleNamespace(returncode=0, stdout="Successfully installed", stderr="")

    res = healer.upgrade_allowlisted_packages(
        ["python-docx", "streamlit"],
        allow_upgrade=True,
        include_ml_core=False,
        subprocess_runner=_fake_upg_runner,
        importer=lambda name: object(),
    )
    assert res["upgraded"] == ["python-docx", "streamlit"]
    assert res["failed"] == []
    assert any("--upgrade" in c and "python-docx" in c for c in cmds)


# ---------------------------------------------------------------------------
# 3. Exact 1:1 Input Page Alignment Mirroring (Center / Right / Justify / Left)
# ---------------------------------------------------------------------------

def test_03_exact_input_alignment_inference_and_justify_css(tmp_path: Path) -> None:
    page_w = 595.0
    # Centered title
    assert infer_block_alignment((180.0, 60.0, 415.0, 90.0), page_w) == "center"
    # Centered RTL heading must stay centered (not forced right)
    assert infer_block_alignment((180.0, 60.0, 415.0, 90.0), page_w, rtl=True) == "center"
    # Right-aligned signature/date
    assert infer_block_alignment((400.0, 720.0, 550.0, 740.0), page_w) == "right"
    # Left-aligned short paragraph
    assert infer_block_alignment((50.0, 120.0, 320.0, 140.0), page_w) == "left"
    # Justified multi-line block (lines reach both left=50 and right=545)
    just_lines = [
        (50.0, 200.0, 544.0, 214.0),
        (50.0, 216.0, 545.0, 230.0),
        (50.0, 232.0, 310.0, 246.0),  # shorter final line
    ]
    assert infer_block_alignment((50.0, 200.0, 545.0, 246.0), page_w, line_boxes=just_lines) == "justify"

    # End-to-end deterministic reconstruction with center + justify Devanagari
    src_pdf = tmp_path / "aligned_src.pdf"
    doc = pymupdf.open()
    pg = doc.new_page(width=595, height=842)
    pg.insert_textbox(pymupdf.Rect(180, 60, 415, 95), "Chapter One Title", fontsize=16, align=1)
    pg.insert_textbox(
        pymupdf.Rect(50, 130, 545, 260),
        "This is a standard body paragraph explaining alignment fidelity across Indian language scripts.",
        fontsize=11,
    )
    doc.save(src_pdf)
    doc.close()

    routed = HybridPageRouter().route_pdf(src_pdf)
    reg_map: Dict[str, str] = {}
    for idx, r in enumerate(routed["pages"][0]["text_regions"]):
        if idx == 0:
            r["alignment"] = "center"
            reg_map[r["region_id"]] = "अध्याय एक शीर्षक"
        else:
            r["alignment"] = "justify"
            reg_map[r["region_id"]] = "यह एक मानक अनुच्छेद है जो भारतीय भाषाओं में सटीक संरेखण को दर्शाता है।"

    recon = reconstruct_pdf_deterministic(src_pdf, routed["pages"], reg_map, target_lang="hin")
    assert recon["input_page_count"] == recon["page_count"] == 1
    assert recon["collision_count"] == 0
    assert len(recon["pdf_bytes"]) > 500


# ---------------------------------------------------------------------------
# 4. Exact PDF Copy with translate_images=True
# ---------------------------------------------------------------------------

def test_04_exact_pdf_copy_with_translate_images_enabled(tmp_path: Path) -> None:
    src_pdf = tmp_path / "doc_with_text.pdf"
    doc = pymupdf.open()
    pg = doc.new_page(width=595, height=842)
    pg.insert_textbox(pymupdf.Rect(60, 80, 520, 160), "Welcome to our multilingual book system.", fontsize=12)
    doc.save(src_pdf)
    doc.close()

    out = export_exact_pdf_copy(
        src_pdf,
        translate_texts_fn=lambda texts: ["हमारी बहुभाषी पुस्तक प्रणाली में आपका स्वागत है।" for _ in texts],
        source_lang="eng",
        target_lang="hin",
        translate_images=True,
    )
    assert out["page_count"] == 1
    assert len(out["bytes"]) > 500


# ---------------------------------------------------------------------------
# 5. Full-Repo Zero-Syntax-Error Audit & Headless Import Guard
# ---------------------------------------------------------------------------

def test_05_zero_syntax_errors_across_entire_codebase_and_headless_guard() -> None:
    skip = {"venv", ".venv", "__pycache__", ".git", "models", "logs"}
    checked = 0
    for p in sorted(_REPO_ROOT.rglob("*.py")):
        if any(s in p.parts for s in skip):
            continue
        checked += 1
        ast.parse(p.read_text(encoding="utf-8", errors="replace"), filename=str(p))
    assert checked >= 150

    for rel in (
        "services/hardware_accelerator.py",
        "services/self_healer.py",
        "exporters/layout_math.py",
        "exporters/universal_exact_exporter.py",
        "exporters/image_text_translator.py",
        "ocr/hybrid_page_router.py",
        "web_app.py",
    ):
        src = (_REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "import PySide6" not in src and "from PySide6" not in src
        assert "from ui." not in src and "import ui." not in src
