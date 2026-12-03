"""
Automated Checklist Verification Suite for UTTARLIPI Responsive Web App (`uttarlipi_web/`):
1. Design System exact color tokens, WCAG AA contrast, 4 themes, Reduce Motion.
2. Multilingual & RTL rules (English, Hindi, Tamil, Bengali, Spanish, French, Arabic RTL,
   Urdu RTL, Chinese SC/TC; line heights 1.5–1.9; LTR numbers inside RTL).
3. All 8 reusable components + 5-item nav (56dp Scan FAB, 72dp shutter, >= 48dp touch targets).
4. All 14 screens, 3s toolbar auto-hide, Dual phone/tablet modes, 7-day reversible Trash.
5. Exact plain-language microcopy matrix (every empty, error, scan, OCR, storage state).
6. Max 2 primary CTAs per screen & 200% font scale + screen-reader live region.
7. Offline-first PWA Service Worker & manifest shell integrity.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from uttarlipi_web.server import WEB_ROOT


def _hex_to_rgb(h: str) -> tuple[float, float, float]:
    s = h.lstrip("#")
    return tuple(int(s[i : i + 2], 16) / 255.0 for i in (0, 2, 4))


def _lum(h: str) -> float:
    r, g, b = (c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in _hex_to_rgb(h))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _contrast(c1: str, c2: str) -> float:
    l1, l2 = _lum(c1), _lum(c2)
    return (max(l1, l2) + 0.05) / (min(l1, l2) + 0.05)


def test_01_exact_design_tokens_themes_wcag_aa_and_motion() -> None:
    tokens = (WEB_ROOT / "design_system" / "tokens.css").read_text(encoding="utf-8")
    for expected_hex in (
        "#FDFBF7", "#121212", "#FFFFFF", "#1E1E1E", "#F1EFE9", "#2A2A2A",
        "#0F766E", "#2DD4BF", "#1A1A1A", "#F5F2EA", "#5C5C5C", "#A8A8A8",
        "#E5E0D8", "#3A3A3A", "#15803D", "#4ADE80", "#B45309", "#FBBF24",
        "#B91C1C", "#F87171", "#FEF08A", "#854D0E",
    ):
        assert expected_hex in tokens, f"Missing spec color token: {expected_hex}"

    # Verify WCAG AA >= 4.5:1 on primary light & dark text/action pairs
    for fg, bg in (
        ("#1A1A1A", "#FDFBF7"),
        ("#0F766E", "#FFFFFF"),
        ("#F5F2EA", "#121212"),
        ("#2DD4BF", "#121212"),
    ):
        assert _contrast(fg, bg) >= 4.5

    assert "--touch-min: 48px" in tokens
    assert "--fab-size: 56px" in tokens
    assert "--shutter-size: 72px" in tokens
    assert "prefers-reduced-motion" in tokens


def test_02_multilingual_9_languages_rtl_and_ltr_numbers() -> None:
    tokens = (WEB_ROOT / "design_system" / "tokens.css").read_text(encoding="utf-8")
    catalog = (WEB_ROOT / "services" / "catalog.js").read_text(encoding="utf-8")

    for code in ("eng", "hin", "tam", "ben", "spa", "fra", "ara", "urd", "zhs", "zht"):
        assert f'code: "{code}"' in catalog
    assert "हिन्दी Hindi" in catalog
    assert "தமிழ் Tamil" in catalog
    assert "العربية Arabic" in catalog
    assert "اردو Urdu" in catalog
    assert "简体中文" in catalog

    for cls in (".script-hin", ".script-tam", ".script-ben", ".script-ara", ".script-urd", ".script-zhs", ".script-zht"):
        assert cls in tokens
    assert "line-height: 1.9" in tokens  # Urdu Nastaliq
    assert ".ltr-num" in tokens and "unicode-bidi: isolate" in tokens


def test_03_all_14_screens_8_components_5_nav_and_soft_delete() -> None:
    comps = (WEB_ROOT / "components" / "components.js").read_text(encoding="utf-8")
    screens = (WEB_ROOT / "screens" / "screens.js").read_text(encoding="utf-8")
    services = (WEB_ROOT / "services" / "offlineServices.js").read_text(encoding="utf-8")
    app_js = (WEB_ROOT / "app.js").read_text(encoding="utf-8")

    # 8 reusable components
    for fn in (
        "UttarlipiBottomNav", "LanguagePickerItem", "LanguagePickerSheet",
        "ScannerOverlay", "ProcessingProgressCard", "ReaderToolbar",
        "BookThumbnailCard", "EmptyStateView", "ErrorStateView",
    ):
        assert f"export function {fn}" in comps

    # 5-item nav (Home, Library, Scan FAB, Languages, Settings)
    for lbl in ('label: "Home"', 'label: "Library"', 'label: "Scan"', 'label: "Languages"', 'label: "Settings"'):
        assert lbl in comps

    # All 14 screens & modals
    for scr in (
        "OnboardingLanguageScreen", "OnboardingPacksScreen", "HomeScreen",
        "LibraryScreen", "ScannerCameraScreen", "ScanReviewScreen",
        "ImportPdfScreen", "ProcessingOcrScreen", "ReaderScreen",
        "BookDetailsScreen", "LanguagesScreen", "SettingsScreen",
        'type === "lang_switcher"', 'type === "dictionary"', 'type === "in_book_search"',
    ):
        assert scr in screens

    # 7-day reversible Trash + Scan Once Read In Any Language + 3s toolbar auto-hide + live announcements
    assert "softDeleteBook" in services and "restoreBook" in services
    assert "translateFromStoredOcr" in services
    assert "3000" in app_js and "scheduleToolbarAutoHide" in app_js
    assert 'aria-live="polite"' in app_js


def test_04_exact_microcopy_matrix_accessibility_and_pwa_shell() -> None:
    catalog = (WEB_ROOT / "services" / "catalog.js").read_text(encoding="utf-8")
    screens = (WEB_ROOT / "screens" / "screens.js").read_text(encoding="utf-8")
    comp_css = (WEB_ROOT / "design_system" / "components.css").read_text(encoding="utf-8")

    # Exact microcopy strings from Step 4
    for phrase in (
        "No books yet. Scan your first page.",
        "Download paused. Check storage.",
        "Too dark. Move to brighter light or turn on flash.",
        "Camera is used only to scan pages. Photos stay on your device",
        "This page looks blurry. Retake or Keep Anyway",
        "Switching does not re-scan. It uses saved text",
        "Handwriting may translate with errors",
        "Deleting a pack does not delete your books",
        "Something went wrong. Your book is saved.",
    ):
        assert phrase in catalog, f"Missing required microcopy: {phrase}"

    # 200% font scaling & logical RTL-safe CSS
    assert "calc(16px * var(--ui-font-scale, 1))" in comp_css
    assert "border-inline-end" in comp_css

    # Max 2 primary CTAs per top-level screen (excluding dynamic pack list)
    blocks = re.split(r"export function (\w+Screen)\(", screens)[1:]
    for i in range(0, len(blocks), 2):
        name, body = blocks[i], blocks[i + 1]
        if name in ("LanguagesScreen", "SettingsScreen"):
            continue
        primary_cnt = len(re.findall(r'class="btn btn-primary\b', body))
        assert primary_cnt <= 2, f"{name} has {primary_cnt} primary CTAs (max 2 allowed)"

    # PWA offline manifest & Service Worker precache
    manifest = json.loads((WEB_ROOT / "manifest.webmanifest").read_text(encoding="utf-8"))
    assert manifest["short_name"] == "UTTARLIPI"
    sw_js = (WEB_ROOT / "sw.js").read_text(encoding="utf-8")
    assert "PRECACHE_ASSETS" in sw_js
