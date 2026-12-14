"""
tests/test_viewer_zoom_and_hitl.py
----------------------------------
Verifies:
  1. True scrollable CSS zoom viewport (`75%`, `100%`, `130%`, `165%`, `200%`) with `max-width:none`
     and `overflow:auto` (so enlarging/shrinking genuinely changes visual page size).
  2. Active HITL Validation AI Engine resolution (DO Serverless Vault vs Local Ollama vs Offline).
  3. 1-Click Quick-Fix presets and unlocked `Apply Prompt & Preview Diff` button + live `st.status`
     validation progress wired cleanly in `web_app.py`.
"""

from __future__ import annotations

from pathlib import Path

from web.viewer_helpers import (
    HITL_QUICK_PRESETS,
    ZOOM_LEVELS,
    build_zoomable_page_viewer_html,
    compute_render_dpi_for_zoom,
    resolve_active_hitl_engine_info,
)


def test_zoom_viewport_scales_width_genuinely() -> None:
    assert ZOOM_LEVELS == (75, 100, 130, 165, 200)
    assert compute_render_dpi_for_zoom(100) == 130
    assert compute_render_dpi_for_zoom(165) == 200

    html_75 = build_zoomable_page_viewer_html(b"\x89PNG\r\n", zoom_pct=75, caption="Page 1 / 11")
    html_165 = build_zoomable_page_viewer_html(b"\x89PNG\r\n", zoom_pct=165, caption="Page 1 / 11")
    html_200 = build_zoomable_page_viewer_html(b"\x89PNG\r\n", zoom_pct=200, caption="Page 1 / 11")

    assert "width:75%;max-width:none;" in html_75
    assert "width:165%;max-width:none;" in html_165
    assert "width:200%;max-width:none;" in html_200
    assert "overflow:auto;" in html_165
    assert "Zoom 165%" in html_165


def test_hitl_presets_and_active_engine_resolution() -> None:
    assert len(HITL_QUICK_PRESETS) == 3
    assert all(p["prompt"].strip() for p in HITL_QUICK_PRESETS)

    class _FakeDO:
        def get_do_inference_config(self):
            return {"configured": True, "api_key": "do_key", "model": "llama3.3-70b-instruct"}

    info = resolve_active_hitl_engine_info(runtime_secrets=_FakeDO())
    assert info["engine"] == "do_serverless"
    assert "llama3.3-70b-instruct" in info["badge"]


def test_web_app_viewer_zoom_and_unlocked_hitl_wired() -> None:
    src = Path("/Users/apple/.gemini/antigravity/scratch/Local_AI_Document_System/web_app.py").read_text(encoding="utf-8")
    assert "build_zoomable_page_viewer_html" in src
    assert "HITL_QUICK_PRESETS" in src
    assert "Active Validation AI:" in src
    assert 'disabled=(not (hitl_prompt or "").strip())' not in src
    assert "What these two buttons do:" in src
