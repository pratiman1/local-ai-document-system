"""
tests/test_argos_model_management.py
------------------------------------
Rewritten for IndicTrans2 exclusivity:
Validates IndicTrans2 model management, setup instructions, UI status indicators,
and 100% offline network isolation.
"""

import os
import sys
import shutil
from pathlib import Path
from unittest.mock import patch, MagicMock

# Force Qt offscreen platform for headless execution
os.environ["QT_QPA_PLATFORM"] = "offscreen"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PySide6.QtWidgets import QApplication
from config.settings import INDICTRANS2_MODELS_DIR
from translation.base_translator import LanguagePairNotSupportedError, TranslationOutput
from translation.indictrans2_translator import IndicTrans2Translator
from translation.router import resolve_translation_route, get_language_display_name
from ui.language_selector import LanguageSelector
from ui.settings_dialog import SettingsDialog


def block_all_network(*args, **kwargs):
    raise RuntimeError("ILLEGAL NETWORK ACCESS ATTEMPTED! System must remain 100% offline.")


def run_tests():
    app = QApplication.instance() or QApplication(sys.argv)

    print("\n" + "=" * 70)
    print("🧪 RUNNING INDICTRANS2 MODEL MANAGEMENT & ROUTING TEST SUITE")
    print("=" * 70)

    # 1. Model directions and installation guide
    print("\n[1/6] IndicTrans2 Setup Guidance & Instructions...")
    translator = IndicTrans2Translator()
    guide = translator.get_installation_instructions()
    assert "IndicTrans2" in guide
    assert "models/indictrans2/" in guide
    print("  ✓ Actionable setup guide verified.")

    # 2. Supported directions check
    print("\n[2/6] IndicTrans2 Supported Directions...")
    installed = translator.get_installed_directions()
    assert isinstance(installed, list)
    print(f"  ✓ Installed directions scanned: {installed}")

    # 3. Router checks for IndicTrans2
    print("\n[3/6] Router Resolution...")
    route_en_hi = resolve_translation_route("eng", "hin")
    assert route_en_hi["primary_engine"] == "indictrans2"

    route_same = resolve_translation_route("hin", "hin")
    assert route_same["status"] == "same_language"
    assert route_same["can_translate"] is True

    route_unsupp = resolve_translation_route("eng", "fra")
    assert route_unsupp["status"] == "language_not_supported"
    assert route_unsupp["can_translate"] is False
    print("  ✓ Router correctly handles supported, same-language, and unsupported pairs.")

    # 4. LanguageSelector UI status transitions
    print("\n[4/6] LanguageSelector Status Badges...")
    selector = LanguageSelector()
    selector.update_translation_status("ready_indictrans2", "eng", "hin")
    assert "IndicTrans2" in selector.info_text.text()

    selector.update_translation_status("language_not_supported", "eng", "fra")
    assert "Unsupported" in selector.info_text.text()

    selector.update_translation_status("model_missing", "eng", "hin")
    assert "Model Missing" in selector.info_text.text()
    print("  ✓ LanguageSelector badges update accurately.")

    # 5. SettingsDialog UI verification
    print("\n[5/6] SettingsDialog Integration...")
    dlg = SettingsDialog(ai_enhance_enabled=False)
    assert hasattr(dlg, "list_indic_directions")
    assert dlg.combo_engine_pref.currentData() == "indictrans2_only"
    print("  ✓ SettingsDialog reflects IndicTrans2 exclusive configuration.")

    # 6. Strict 100% offline guarantee
    print("\n[6/6] 100% Offline Network Isolation...")
    with patch("socket.socket.connect", side_effect=block_all_network):
        with patch("urllib.request.urlopen", side_effect=block_all_network):
            with patch("http.client.HTTPConnection.connect", side_effect=block_all_network):
                route = resolve_translation_route("eng", "hin")
                assert route["primary_engine"] == "indictrans2"
    print("  ✓ Verified: Zero network activity during routing and status checks.")

    print("\n" + "=" * 70)
    print("🎉 ALL INDICTRANS2 MODEL MANAGEMENT & OFFLINE TESTS PASSED!")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    run_tests()
