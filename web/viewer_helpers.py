"""
web/viewer_helpers.py
---------------------
Pure-Python helpers for the Book Library Pre-Download Viewer & Human-in-the-Loop (HITL)
Validation panel:
  1. `build_zoomable_page_viewer_html` — true scrollable CSS zoom (`75%`..`200%`) so
     enlarging/shrinking actually changes visual page size instead of clamping to 100%.
  2. `HITL_QUICK_PRESETS` — 1-click AI correction presets so users never hit a greyed-out button.
  3. `resolve_active_hitl_engine_info` — identifies the live AI model (Admin Vault DO Serverless
     vs Local Ollama vs Offline Rules) before and during HITL validation.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import base64
import html as html_lib
from typing import Any, Dict, List, Optional, Tuple

ZOOM_LEVELS: Tuple[int, ...] = (75, 100, 130, 165, 200)

HITL_QUICK_PRESETS: Tuple[Dict[str, str], ...] = (
    {
        "id": "grammar_flow",
        "label": "✨ Fix Grammar & Flow",
        "prompt": "Fix awkward phrasing, grammar, and sentence flow into natural, fluent target-language prose without changing any numbers, dates, or names.",
    },
    {
        "id": "literary_polish",
        "label": "📖 Make Natural & Literary",
        "prompt": "Polish this page into publication-grade, human-sounding literary style while keeping 100% of original facts, headings, and terminology intact.",
    },
    {
        "id": "ocr_matra_fix",
        "label": "🔍 Fix Matras & OCR Typos",
        "prompt": "Fix any broken Indic vowel signs (matras), conjuncts, punctuation, or OCR spelling errors while preserving exact meaning and numbers.",
    },
)


def compute_render_dpi_for_zoom(zoom_pct: int) -> int:
    """Chooses crisp rasterization DPI so enlarged zoom levels stay razor-sharp."""
    z = max(50, min(250, int(zoom_pct or 100)))
    if z >= 165:
        return 200
    if z >= 130:
        return 165
    return 130


def build_zoomable_page_viewer_html(
    png_bytes: bytes,
    *,
    zoom_pct: int = 100,
    caption: str = "",
    max_height_px: int = 760,
) -> str:
    """
    Renders a PNG page inside a scrollable viewport where `width:{zoom_pct}%; max-width:none;`
    genuinely shrinks (<100%) or enlarges (>100%) the document page.
    """
    z = max(50, min(250, int(zoom_pct or 100)))
    b64 = base64.b64encode(png_bytes or b"").decode("ascii")
    safe_cap = html_lib.escape(caption or "")
    cap_html = (
        f"<div style='text-align:center;font-size:12px;color:#475569;margin-top:8px;font-weight:500;'>"
        f"{safe_cap} · Zoom {z}%</div>"
        if safe_cap
        else ""
    )
    return (
        f"<div style='width:100%;max-height:{int(max_height_px)}px;overflow:auto;"
        f"border:1px solid #cbd5e1;border-radius:10px;background:#f8fafc;padding:12px;box-sizing:border-box;'>"
        f"<div style='text-align:center;'>"
        f"<img src='data:image/png;base64,{b64}' "
        f"style='width:{z}%;max-width:none;height:auto;display:inline-block;"
        f"background:#ffffff;box-shadow:0 2px 10px rgba(15,23,42,0.10);border-radius:4px;' />"
        f"</div>"
        f"{cap_html}"
        f"</div>"
    )


def resolve_active_hitl_engine_info(
    *,
    preferred_ollama_model: str = "qwen2.5:1.5b-instruct",
    runtime_secrets: Optional[Any] = None,
) -> Dict[str, str]:
    """
    Determines which AI engine is active for Human-in-the-Loop validation so the UI
    can show it clearly before and during execution.
    """
    try:
        rts = runtime_secrets
        if rts is None:
            from services.runtime_secrets import get_runtime_secrets_service
            rts = get_runtime_secrets_service()
        do_cfg = rts.get_do_inference_config()
        if do_cfg.get("configured") and do_cfg.get("api_key"):
            mod = str(do_cfg.get("model") or "llama3.3-70b-instruct")
            return {
                "engine": "do_serverless",
                "model": mod,
                "badge": f"☁️ DigitalOcean Serverless Inference (`{mod}` · Admin Vault)",
            }
        sub = rts.get_active_ai_subsystem_summary()
        if str(sub.get("active_provider") or "") == "ollama":
            mod = str(sub.get("model") or preferred_ollama_model)
            return {
                "engine": "local_ollama",
                "model": mod,
                "badge": f"🦙 Local Ollama (`{mod}`)",
            }
    except Exception:
        pass

    return {
        "engine": "local_ollama_or_offline",
        "model": preferred_ollama_model,
        "badge": f"🦙 Local Ollama (`{preferred_ollama_model}`) · falls back to 🛠️ Offline Grammar Rules if Ollama is stopped",
    }
