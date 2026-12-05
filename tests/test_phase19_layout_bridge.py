"""
tests/test_phase19_layout_bridge.py
-----------------------------------
Phase 19 automated offline verification for:
1. Native Formula/Math detection (`is_formula_span_or_block`: math fonts, Unicode math,
   display equations, non-false-positive on prose) + Tier 1 pixel-preservation with 0 overlap.
2. Stdlib IndicTrans2 OpenAI-Compatible Bridge (`handle_chat_completion_payload`):
   ignores system prompts, strips wrappers, masks/restores `$E=mc^2$` and `$$\\int_0^1 x^2 dx$$`,
   calls mocked `IndicTrans2Translator.translate_batch(...)`, and validates target script.
3. Pluggable `export_precision_layout_pdf`: routes to mocked `doctranslater` and `yanfu`
   (`shell=False`) and cleanly falls back to Tier 1 `native_formula_math` when unavailable.
4. `scripts/validate_pdf_preservation.py` passes on a 2-column synthetic PDF with an embedded
   image and a math formula.
5. Zero `PySide6`/`ui.*` imports + `SelfHealingManager.check_all_dependencies()` reports `layout_engines`.
"""

from __future__ import annotations

import builtins
import io
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List

import pymupdf
import pytest
from PIL import Image

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from exporters.layout_pdf_engine import export_precision_layout_pdf
from ocr.hybrid_page_router import HybridPageRouter, is_formula_span_or_block
from scripts.validate_pdf_preservation import validate_pdf_preservation
from services.indictrans_openai_bridge import (
    handle_chat_completion_payload,
    mask_protected_segments,
    restore_protected_segments,
)
from services.self_healer import SelfHealingManager
from translation.base_translator import TranslationOutput


def _make_2col_image_and_formula_pdf(path: Path) -> Path:
    """Creates a 2-column synthetic PDF with an embedded raster image and a display math formula."""
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)

    # Left column prose
    page.insert_textbox(
        pymupdf.Rect(50, 70, 270, 240),
        "Left column introduction discussing energy conservation and physical laws in classical mechanics.",
        fontsize=11,
        fontname="helv",
    )
    # Right column prose
    page.insert_textbox(
        pymupdf.Rect(310, 70, 540, 240),
        "Right column explanation of integral calculus and mathematical modeling in modern physics.",
        fontsize=11,
        fontname="helv",
    )
    # Standalone display math formula block (must be detected as formula & NOT redacted!)
    page.insert_textbox(
        pymupdf.Rect(160, 290, 440, 330),
        "$$E = mc^2$$",
        fontsize=13,
        fontname="helv",
    )
    # Embedded raster image below the formula
    img = Image.new("RGB", (200, 120), color=(40, 110, 190))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    page.insert_image(pymupdf.Rect(170, 380, 420, 520), stream=buf.getvalue())

    doc.save(str(path))
    doc.close()
    return path


# ---------------------------------------------------------------------------
# 1. Formula/Math Detection & Tier 1 Zero-Overlap Protection
# ---------------------------------------------------------------------------

def test_01_formula_detection_and_tier1_protection(tmp_path: Path) -> None:
    # A. Math font family block (CMMI10)
    cmmi_blk = {"lines": [{"spans": [{"font": "CMMI10", "text": "x + y = z"}]}]}
    assert is_formula_span_or_block(cmmi_blk) is True

    # B. Unicode math operator block
    uni_blk = {"lines": [{"spans": [{"font": "Helvetica", "text": "∑_{i=1}^n α_i ≤ ∞"}]}]}
    assert is_formula_span_or_block(uni_blk) is True

    # C. Display LaTeX equation
    latex_blk = {"lines": [{"spans": [{"font": "Helvetica", "text": "$$\\int_0^1 x^2 dx = 1/3$$"}]}]}
    assert is_formula_span_or_block(latex_blk) is True

    # D. Normal English prose must NOT be flagged as formula
    prose_blk = {
        "lines": [
            {"spans": [{"font": "Helvetica", "text": "This normal English paragraph explains chapter one clearly."}]}
        ]
    }
    assert is_formula_span_or_block(prose_blk) is False

    # E. HybridPageRouter routes formula to `graphics` (kind="formula") and excludes from `text_regions`
    src_pdf = _make_2col_image_and_formula_pdf(tmp_path / "src_2col.pdf")
    routed = HybridPageRouter().route_pdf(src_pdf)
    p1 = routed["pages"][0]
    formula_obs = [g for g in p1["graphics"] if g.get("kind") == "formula"]
    image_obs = [g for g in p1["graphics"] if g.get("kind") == "image"]
    assert len(formula_obs) >= 1
    assert len(image_obs) == 1
    assert all("E = mc^2" not in r["text"] for r in p1["text_regions"])


# ---------------------------------------------------------------------------
# 2. OpenAI Loopback Bridge Adapter (Formula Masking + Mocked IndicTrans2)
# ---------------------------------------------------------------------------

def test_02_openai_bridge_masks_formulas_and_calls_indictrans2_batch() -> None:
    seen_batches: List[List[str]] = []

    class _MockIndicTrans2:
        def configure_decoding(self, num_beams: int = 1, batch_size: int = 1) -> None:
            self.cfg = (num_beams, batch_size)

        def translate_batch(self, texts: List[str], source: str, target: str) -> List[TranslationOutput]:
            assert source == "eng" and target == "hin"
            seen_batches.append(list(texts))
            return [
                TranslationOutput(
                    translated_text=f"अनुवादित पाठ: {t}",
                    source_language=source,
                    target_language=target,
                )
                for t in texts
            ]

    payload = {
        "model": "indictrans2:eng->hin",
        "messages": [
            {"role": "system", "content": "You are a helpful assistant. Never change math."},
            {
                "role": "user",
                "content": (
                    "Translate to Hindi: Einstein showed $E=mc^2$ and the integral "
                    "$$\\int_0^1 x^2 dx$$ in physics."
                ),
            },
        ],
    }

    resp = handle_chat_completion_payload(payload, translator=_MockIndicTrans2())
    assert resp["object"] == "chat.completion"
    content = resp["choices"][0]["message"]["content"]

    # System prompt ignored; "Translate to Hindi:" stripped; batch received placeholders instead of raw math
    assert len(seen_batches) == 1
    sent_text = seen_batches[0][0]
    assert "helpful assistant" not in sent_text
    assert "Translate to Hindi" not in sent_text
    assert "$E=mc^2$" not in sent_text
    assert "__MATH_" in sent_text

    # Restored output contains exact untouched LaTeX formulas + Hindi translation
    assert "$E=mc^2$" in content
    assert "$$\\int_0^1 x^2 dx$$" in content
    assert "अनुवादित पाठ" in content

    # Direct mask/restore round-trip with tags & code
    m, mp = mask_protected_segments("See <b>note</b> with `x=1` and $a+b$.")
    assert restore_protected_segments(m, mp) == "See <b>note</b> with `x=1` and $a+b$."


# ---------------------------------------------------------------------------
# 3. Pluggable Layout PDF Engine (Tier 2 Mocked Routing + Tier 1 Fallback)
# ---------------------------------------------------------------------------

def test_03_export_precision_layout_pdf_tier2_routing_and_tier1_fallback(tmp_path: Path) -> None:
    src_pdf = _make_2col_image_and_formula_pdf(tmp_path / "src.pdf")
    translated_pages = {
        "1": {
            "translated_text": (
                "बायां स्तंभ परिचय जो ऊर्जा संरक्षण और भौतिक नियमों की व्याख्या करता है।\n\n"
                "दायां स्तंभ आधुनिक भौतिकी में समाकलन गणित की व्याख्या करता है।"
            )
        }
    }

    # A. Tier 2 mocked DocTranslater routing (shell=False verified)
    seen_cmds: List[List[str]] = []
    out_dt = tmp_path / "out_dt.pdf"

    def _mock_dt_run(cmd: List[str], **kwargs: Any) -> Any:
        assert kwargs.get("shell") is not True
        seen_cmds.append(cmd)
        out_dt.write_bytes(src_pdf.read_bytes())
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")

    res_dt = export_precision_layout_pdf(
        src_pdf,
        out_dt,
        source_lang="eng",
        target_lang="hin",
        engine_preference="auto",
        subprocess_runner=_mock_dt_run,
        bridge_health_fn=lambda _u: True,
        which_fn=lambda name: "/usr/local/bin/doctranslater" if name == "doctranslater" else None,
    )
    assert res_dt["engine_used"] == "doctranslater"
    assert seen_cmds[0][0] == "/usr/local/bin/doctranslater"
    assert "--ocr-mode" in seen_cmds[0]

    # B. Tier 1 fallback when Tier 2 binaries/bridge are absent
    out_t1 = tmp_path / "out_tier1.pdf"
    res_t1 = export_precision_layout_pdf(
        src_pdf,
        out_t1,
        source_lang="eng",
        target_lang="hin",
        translated_pages=translated_pages,
        engine_preference="auto",
        bridge_health_fn=lambda _u: False,
        which_fn=lambda _n: None,
    )
    assert res_t1["engine_used"] == "native_formula_math"
    assert res_t1["page_count"] == 1
    assert res_t1["collision_count"] == 0
    assert res_t1["preserved_images"] == 1
    assert res_t1["preserved_formulas"] >= 1
    assert out_t1.is_file()


# ---------------------------------------------------------------------------
# 4. Preservation Validator on 2-Column PDF with Image & Formula
# ---------------------------------------------------------------------------

def test_04_validate_pdf_preservation_passes_on_tier1_output(tmp_path: Path) -> None:
    src_pdf = _make_2col_image_and_formula_pdf(tmp_path / "val_src.pdf")
    out_pdf = tmp_path / "val_out.pdf"
    export_precision_layout_pdf(
        src_pdf,
        out_pdf,
        source_lang="eng",
        target_lang="spa",
        translated_pages={
            "1": {
                "translated_text": (
                    "Introduccion de columna izquierda sobre conservacion de energia.\n\n"
                    "Explicacion de columna derecha sobre calculo integral en fisica."
                )
            }
        },
        engine_preference="native_formula_math",
    )

    report = validate_pdf_preservation(src_pdf, out_pdf, bbox_tolerance_pt=4.0)
    assert report["passed"] is True, f"Preservation issues: {report['issues']}"
    assert report["source_pages"] == report["output_pages"] == 1
    assert report["source_images"] == report["output_images"] == 1
    assert report["source_formulas"] >= 1
    assert report["overlap_collisions"] == 0


# ---------------------------------------------------------------------------
# 5. Headless Import Guard & SelfHealer Layout Engine Reporting
# ---------------------------------------------------------------------------

def test_05_headless_imports_and_self_healer_layout_engines(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import = builtins.__import__

    def _blocked_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "PySide6" or name.startswith("PySide6.") or name == "ui" or name.startswith("ui."):
            raise ImportError(f"Blocked forbidden GUI import: {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _blocked_import)
    for rel in (
        "ocr/hybrid_page_router.py",
        "exporters/layout_math.py",
        "exporters/layout_pdf_engine.py",
        "services/indictrans_openai_bridge.py",
        "scripts/indictrans_server.py",
        "scripts/validate_pdf_preservation.py",
    ):
        src = Path(_REPO_ROOT, rel).read_text(encoding="utf-8")
        assert "import PySide6" not in src and "from PySide6" not in src
        assert "from ui." not in src and "import ui." not in src

    healer = SelfHealingManager(base_dir=tmp_path)
    deps = healer.check_all_dependencies(probe_services=False)
    assert "layout_engines" in deps
    assert "tier2_ready" in deps["layout_engines"]


# ---------------------------------------------------------------------------
# 6. Automated Yanfu Isolated Self-Heal & Main-Venv Protection Guard
# ---------------------------------------------------------------------------

def test_06_yanfu_isolated_self_heal_and_main_venv_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LOCALAI_YANFU_BIN", raising=False)
    healer = SelfHealingManager(base_dir=tmp_path)

    # 1. Must refuse to install into the active main sys.prefix venv
    with pytest.raises(ValueError, match="Refusing to install"):
        healer.install_yanfu_isolated(venv_dir=Path(sys.prefix), allow_install=True)

    # 2. Opt-in guard: allow_install=False must do nothing
    skipped = healer.install_yanfu_isolated(venv_dir=tmp_path / "venv_yanfu", allow_install=False)
    assert skipped["ok"] is False
    assert skipped["yanfu_bin"] is None

    # 3. Mocked isolated install with Python 3.11 + shell=False verification
    recorded_cmds: list[list[str]] = []
    target_venv = tmp_path / "venv_yanfu"

    def _fake_runner(cmd: list[str], **kwargs: Any) -> Any:
        assert kwargs.get("shell", False) is False
        recorded_cmds.append(list(cmd))
        if "-c" in cmd:
            return SimpleNamespace(returncode=0, stdout="3.11\n", stderr="")
        if "install" in cmd and "yanfu" in cmd:
            bin_dir = target_venv / "bin"
            bin_dir.mkdir(parents=True, exist_ok=True)
            (bin_dir / "yanfu").write_text("#!/bin/sh\n", encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")

    res = healer.install_yanfu_isolated(
        venv_dir=target_venv,
        allow_install=True,
        subprocess_runner=_fake_runner,
        which_fn=lambda name: "/usr/bin/python3.11" if name == "python3.11" else None,
    )
    assert res["ok"] is True
    assert res["yanfu_bin"] == str(target_venv / "bin" / "yanfu")
    assert any("yanfu" in c for c in recorded_cmds)
    assert os.environ.get("LOCALAI_YANFU_BIN") == str(target_venv / "bin" / "yanfu")


# ---------------------------------------------------------------------------
# 7. Automated 1-Click Yanfu + Bridge Self-Heal & Targeted Self-Heal Hook
# ---------------------------------------------------------------------------

def test_07_yanfu_auto_heal_tier2_end_to_end_and_targeted_heal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LOCALAI_YANFU_BIN", raising=False)
    healer = SelfHealingManager(base_dir=tmp_path)
    target_venv = tmp_path / "venv_yanfu"

    def _fake_runner(cmd: list[str], **kwargs: Any) -> Any:
        if "-c" in cmd:
            return SimpleNamespace(returncode=0, stdout="3.11\n", stderr="")
        if "install" in cmd and "yanfu" in cmd:
            (target_venv / "bin").mkdir(parents=True, exist_ok=True)
            (target_venv / "bin" / "yanfu").write_text("#!/bin/sh\n", encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")

    bridge_started = {"called": False}

    def _fake_bridge_starter(**kwargs: Any) -> dict[str, Any]:
        bridge_started["called"] = True
        return {"started": True, "running": True, "url": "http://127.0.0.1:8099", "detail": "Started mock bridge."}

    res = healer.auto_heal_yanfu_tier2(
        allow_install=True,
        start_bridge=True,
        venv_dir=target_venv,
        subprocess_runner=_fake_runner,
        which_fn=lambda name: "/usr/bin/python3.11" if name == "python3.11" else None,
        bridge_starter=_fake_bridge_starter,
        bridge_health_fn=lambda url: False,
    )
    assert bridge_started["called"] is True
    assert res["tier2_ready"] is True
    assert res["bridge_healthy"] is True
    assert res["yanfu_bin"] == str(target_venv / "bin" / "yanfu")
    assert len(res["actions"]) >= 2

    # Targeted self-heal must include yanfu_tier2 section cleanly
    targeted = healer.run_targeted_self_heal(
        check_directories=False,
        check_sqlite=False,
        check_configs=False,
        check_dependencies=False,
        probe_ollama=False,
        check_models_and_abi=False,
        check_rag_and_tm=False,
        check_job_locks=False,
        check_yanfu_tier2=True,
        auto_start_bridge=False,
    )
    assert "yanfu_tier2" in targeted
    assert any("Yanfu" in a["aspect"] for a in targeted["actions_taken"])


# ---------------------------------------------------------------------------
# 8. On-Demand Bridge Auto-Start During Yanfu Precision Layout Export
# ---------------------------------------------------------------------------

def test_08_export_precision_layout_pdf_auto_starts_bridge_for_yanfu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LOCALAI_YANFU_BIN", raising=False)
    monkeypatch.delenv("LOCALAI_DOCTRANSLATER_BIN", raising=False)
    src_pdf = tmp_path / "src_yanfu.pdf"
    _make_2col_image_and_formula_pdf(src_pdf)
    out_pdf = tmp_path / "out_yanfu.pdf"

    started_calls: list[bool] = []
    ran_cmds: list[list[str]] = []

    def _fake_bridge_starter() -> dict[str, Any]:
        started_calls.append(True)
        return {"started": True, "running": True, "url": "http://127.0.0.1:8099", "detail": "ok"}

    def _fake_subprocess(cmd: list[str], **kwargs: Any) -> Any:
        ran_cmds.append(list(cmd))
        out_pdf.write_bytes(src_pdf.read_bytes())
        return SimpleNamespace(returncode=0, stdout="done", stderr="")

    res = export_precision_layout_pdf(
        src_pdf,
        out_pdf,
        source_lang="eng",
        target_lang="hin",
        engine_preference="yanfu",
        auto_start_bridge=True,
        which_fn=lambda name: "/opt/venv_yanfu/bin/yanfu" if name == "yanfu" else None,
        bridge_health_fn=lambda url: False,
        bridge_starter=_fake_bridge_starter,
        subprocess_runner=_fake_subprocess,
    )
    assert started_calls == [True]
    assert res["engine_used"] == "yanfu"
    assert ran_cmds and ran_cmds[0][0] == "/opt/venv_yanfu/bin/yanfu"
    assert "--openai-base-url" in ran_cmds[0]
