"""
tests/test_phase2a_fixes.py
---------------------------
Focused pytest regression suite for Phase 2A critical bug fixes and data protection:
1. .gitignore protection for customer/debug artifacts while preserving source & glossaries.
2. services/ai_provider.py timeout handling using DEFAULT_TIMEOUT_SECONDS (no NameError).
3. translation/translation_pipeline.py Tuple/QualityIssue imports and safe worker error handling.
4. services/offline_enhancer.py TranslationOutput unwrapping and real glossary schema loading.
5. ui/settings_dialog.py cost input validation without crashing.
6. glossaries/mal.json restoration (37 Malayalam -> Hindi mappings) and GlossaryManager loading.
"""

import json
import os
import socket
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# =========================================================================
# 1. Customer Data Protection (.gitignore)
# =========================================================================

def test_gitignore_protects_customer_artifacts_and_preserves_code():
    must_ignore = [
        "debug/01_raw_english_extracted_text.txt",
        "human_review_flags.md",
        "uploads/customer_book.pdf",
        "nested/customer_contract.pdf",
        "exports/sample_checkpoint.json",
        "doc_extracted.txt",
        "doc_translated.txt",
        "units.json",
        "exports/ai_request_audit.json",
        ".env",
        "secrets.json",
        "models/indictrans2/en-indic/model.safetensors",
    ]
    for path in must_ignore:
        res = subprocess.run(
            ["git", "check-ignore", "-q", path],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"Expected .gitignore to ignore '{path}'"

    must_not_ignore = [
        "requirements.txt",
        "README.md",
        "config/ai_providers.json",
        "glossaries/mal.json",
        "glossaries/hin.json",
        "translation/glossaries/hospitality_en_hi.json",
        "services/ai_provider.py",
        "tests/test_phase2a_fixes.py",
    ]
    for path in must_not_ignore:
        res = subprocess.run(
            ["git", "check-ignore", "-q", path],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
        )
        assert res.returncode == 1, f"Expected .gitignore NOT to ignore '{path}'"


# =========================================================================
# 2A. services/ai_provider.py Timeout Handling
# =========================================================================

def test_ai_provider_direct_socket_timeout_uses_default_timeout_constant():
    from services.ai_provider import OpenAIProvider, AIProviderError, DEFAULT_TIMEOUT_SECONDS

    provider = OpenAIProvider(api_key="sk-test-timeout-key-9999", model_name="gpt-4o-mini")

    with patch("urllib.request.urlopen", side_effect=socket.timeout("read operation timed out")), \
         patch("time.sleep", return_value=None):
        with pytest.raises(AIProviderError) as exc_info:
            provider.enhance("Sample paragraph to enhance.", task="grammar")

    msg = str(exc_info.value)
    assert "timed out" in msg.lower()
    assert f"{DEFAULT_TIMEOUT_SECONDS}s" in msg
    assert "sk-test-timeout-key-9999" not in msg


def test_ai_provider_direct_timeout_error_uses_default_timeout_constant():
    from services.ai_provider import GeminiProvider, AIProviderError, DEFAULT_TIMEOUT_SECONDS

    provider = GeminiProvider(api_key="AIzaSyTestTimeoutKey_1234567890abcdef", model_name="gemini-3.8-flash")

    with patch("urllib.request.urlopen", side_effect=TimeoutError("timed out")), \
         patch("time.sleep", return_value=None):
        with pytest.raises(AIProviderError) as exc_info:
            provider.enhance("Sample paragraph to enhance.", task="grammar")

    msg = str(exc_info.value)
    assert "timed out" in msg.lower()
    assert f"{DEFAULT_TIMEOUT_SECONDS}s" in msg
    assert "AIzaSyTestTimeoutKey" not in msg


# =========================================================================
# 2B. translation/translation_pipeline.py Imports & Error Handling
# =========================================================================

def test_translation_pipeline_imports_tuple_and_quality_issue():
    import translation.translation_pipeline as tp
    from typing import Tuple
    from translation.quality_checker import QualityIssue

    assert tp.Tuple is Tuple
    assert tp.QualityIssue is QualityIssue


def test_translate_units_batch_executes_nested_annotations_and_preserves_units():
    from translation.base_translator import Translator, TranslationOutput
    from translation.translation_pipeline import translate_units_batch

    class _DummyTranslator(Translator):
        def get_name(self): return "Dummy"
        def is_available(self): return True
        def supported_pairs(self): return [("eng", "hin")]
        def is_pair_supported(self, source, target): return True
        def get_installation_instructions(self, missing_pair=None): return ""
        def translate(self, text, source, target):
            return TranslationOutput(translated_text=f"अनुवादित: {text}", source_language=source, target_language=target)
        def translate_batch(self, texts, source, target, max_length=256):
            return [
                TranslationOutput(translated_text=f"अनुवादित: {t}", source_language=source, target_language=target)
                for t in texts
            ]

    units = [
        {"unit_id": "p1_u1", "page": 1, "block_type": "paragraph", "english_text": "The Front Office manages guest check-in.", "is_translatable": True},
        {"unit_id": "p1_u2", "page": 1, "block_type": "page_number", "english_text": "1", "is_translatable": False},
    ]

    with patch("translation.translation_pipeline.log_human_review_flag"):
        res = translate_units_batch(
            units=units,
            page_number=1,
            translator=_DummyTranslator(),
            domain_profile="hospitality",
        )

    assert len(res) == 2
    assert "फ्रंट ऑफिस" in res[0]["hindi_text"]
    assert res[1]["hindi_text"] == "1"


def test_translation_worker_thread_error_handler_does_not_crash():
    from translation.base_translator import Translator
    from translation.quality_checker import QualityIssue
    from translation.translation_pipeline import TranslationWorkerThread

    class _FailingTranslator(Translator):
        def get_name(self): return "FailingEngine"
        def is_available(self): return True
        def supported_pairs(self): return [("eng", "hin")]
        def is_pair_supported(self, source, target): return True
        def get_installation_instructions(self, missing_pair=None): return ""
        def translate(self, text, source, target):
            raise RuntimeError("Simulated inference crash")

    pages = [{"page_number": 1, "text": "This page triggers a simulated failure."}]
    worker = TranslationWorkerThread(
        pages=pages,
        source_lang="eng",
        target_lang="hin",
        translator=_FailingTranslator(),
        doc_id="test_error_handling_doc",
    )

    finished_results = []
    error_results = []
    worker.translation_finished.connect(lambda res: finished_results.append(res))
    worker.translation_error.connect(lambda msg, inst: error_results.append((msg, inst)))

    with patch("translation.translation_pipeline.log_human_review_flag"), \
         patch("translation.translation_pipeline.save_translation_recovery"), \
         patch("translation.translation_pipeline.remove_translation_recovery"):
        worker.run()

    # Worker must handle simulated inference crash cleanly without unhandled exceptions:
    # either fail-fast via translation_error or return a structured error page.
    if error_results:
        assert len(error_results) == 1
        assert "Simulated inference crash" in error_results[0][0]
    else:
        assert len(finished_results) == 1
        result = finished_results[0]
        assert result["success"] is True
        assert len(result["translated_pages"]) == 1
        err_page = result["translated_pages"][0]
        assert "Simulated inference crash" in err_page["error"]
        assert err_page["quality_report"].is_valid is False
        assert len(err_page["quality_report"].issues) == 1
        assert isinstance(err_page["quality_report"].issues[0], QualityIssue)
        assert err_page["quality_report"].issues[0].category == "worker_exception"


# =========================================================================
# 2C. services/offline_enhancer.py Unwrapping & Glossary Schema Lookup
# =========================================================================

def test_offline_enhancer_high_quality_beams_returns_string_not_translation_output():
    from translation.base_translator import TranslationOutput
    from services.offline_enhancer import OfflineEnhancer

    mock_translator = MagicMock()
    mock_translator.is_available.return_value = True
    mock_translator.translate.return_value = TranslationOutput(
        translated_text="यह उच्च गुणवत्ता वाला हिंदी अनुवाद है।",
        source_language="eng",
        target_language="hin",
    )

    enhancer = OfflineEnhancer(primary_engine_name="indictrans2")
    with patch("services.offline_enhancer.get_translator", return_value=mock_translator):
        enhanced, mode_label = enhancer.enhance_page(
            strategy="high_quality",
            source_text="This is a high quality Hindi translation.",
            current_text="पुराना अनुवाद।",
            source_lang="eng",
            target_lang="hin",
        )

    assert isinstance(enhanced, str)
    assert enhanced == "यह उच्च गुणवत्ता वाला हिंदी अनुवाद है।"
    assert "8-Beam" in mode_label


def test_offline_enhancer_glossary_lookup_matches_repo_schema(tmp_path):
    from services.offline_enhancer import OfflineEnhancer

    # Create glossaries matching actual repo schema: {source_lang}.json -> {target_lang: {src: tgt}}
    (tmp_path / "mal.json").write_text(
        json.dumps({"hin": {"ഫ്രണ്ട് ഓഫീസ്": "फ्रंट ऑफिस", "ഹൗസ് കീപ്പിംഗ്": "हाउसकीपिंग"}}, ensure_ascii=False),
        encoding="utf-8",
    )
    (tmp_path / "hin.json").write_text(
        json.dumps({"eng": {"पैदल चलना": "walking"}}, ensure_ascii=False),
        encoding="utf-8",
    )

    enhancer = OfflineEnhancer(glossaries_dir=tmp_path)

    # Target 'hin' (1-arg call) picks up mal.json["hin"] without pulling hin.json["eng"]
    hin_terms = enhancer.get_glossary("hi")
    assert hin_terms["ഫ്രണ്ട് ഓഫീസ്"] == "फ्रंट ऑफिस"
    assert hin_terms["ഹൗസ് കീപ്പിംഗ്"] == "हाउसकीपिंग"
    assert "पैदल चलना" not in hin_terms

    # Target 'eng' picks up hin.json["eng"]
    eng_terms = enhancer.get_glossary("eng", source_lang="hin")
    assert eng_terms["पैदल चलना"] == "walking"

    # Rule-based cleanup applies loaded glossary terms cleanly when source_lang is specified
    cleaned = enhancer.apply_rule_based_cleanup(
        "ഹോട്ടലിൽ ഫ്രണ്ട് ഓഫീസ് सेवा.",
        target_lang="hin",
        source_lang="mal",
    )
    assert "फ्रंट ऑफिस" in cleaned
    assert "ഫ്രണ്ട് ഓഫീസ്" not in cleaned


# =========================================================================
# 2D. ui/settings_dialog.py Cost Validation
# =========================================================================

def test_settings_dialog_validates_cost_input_without_crashing():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QMessageBox
    from ui.settings_dialog import SettingsDialog
    from services.keychain_manager import get_provider_config

    app = QApplication.instance() or QApplication([])
    dlg = SettingsDialog(ai_enhance_enabled=False, current_provider="openai")
    try:
        # 1. Invalid non-numeric input -> warning shown, dialog NOT accepted
        dlg.txt_cost_per_m.setText("not-a-number")
        with patch.object(QMessageBox, "warning") as mock_warn, \
             patch.object(dlg, "accept") as mock_accept:
            dlg._on_save_clicked()
            assert mock_warn.called, "Expected validation warning for non-numeric cost"
            assert not mock_accept.called, "Dialog must not accept invalid cost input"

        # 2. Negative number -> warning shown, dialog NOT accepted
        dlg.txt_cost_per_m.setText("-1.25")
        with patch.object(QMessageBox, "warning") as mock_warn, \
             patch.object(dlg, "accept") as mock_accept:
            dlg._on_save_clicked()
            assert mock_warn.called, "Expected validation warning for negative cost"
            assert not mock_accept.called

        # 3. NaN / inf -> warning shown, dialog NOT accepted
        dlg.txt_cost_per_m.setText("nan")
        with patch.object(QMessageBox, "warning") as mock_warn, \
             patch.object(dlg, "accept") as mock_accept:
            dlg._on_save_clicked()
            assert mock_warn.called, "Expected validation warning for NaN cost"
            assert not mock_accept.called

        # 4. Valid numeric input (with optional leading $) -> accepted and stored as float
        dlg.txt_cost_per_m.setText("$0.15")
        with patch.object(QMessageBox, "warning") as mock_warn, \
             patch.object(dlg, "accept") as mock_accept:
            dlg._on_save_clicked()
            assert not mock_warn.called
            assert mock_accept.called
            cfg = get_provider_config("openai")
            assert cfg["cost_per_m_tokens"] == pytest.approx(0.15)
            assert cfg["price_per_million"] == "0.15"

        # 5. Blank input -> accepted with None
        dlg.txt_cost_per_m.setText("   ")
        with patch.object(QMessageBox, "warning") as mock_warn, \
             patch.object(dlg, "accept") as mock_accept:
            dlg._on_save_clicked()
            assert not mock_warn.called
            assert mock_accept.called
            cfg = get_provider_config("openai")
            assert cfg["cost_per_m_tokens"] is None
    finally:
        dlg.close()


# =========================================================================
# 3. Malayalam Glossary Restoration (glossaries/mal.json)
# =========================================================================

def test_malayalam_to_hindi_glossary_restored_and_loaded():
    from translation.indic_text_processor import GlossaryManager
    from services.offline_enhancer import OfflineEnhancer

    mal_path = PROJECT_ROOT / "glossaries" / "mal.json"
    assert mal_path.is_file(), "glossaries/mal.json must exist"

    raw = json.loads(mal_path.read_text(encoding="utf-8"))
    assert "hin" in raw and isinstance(raw["hin"], dict)
    assert len(raw["hin"]) == 37, f"Expected 37 restored Malayalam->Hindi entries, found {len(raw['hin'])}"

    # Verify via GlossaryManager
    gm = GlossaryManager()
    mal_hin = gm.get_glossary("mal", "hin")
    assert len(mal_hin) >= 37
    assert mal_hin["ഫ്രണ്ട് ഓഫീസ്"] == "फ्रंट ऑफिस"
    assert mal_hin["ഡിപ്പാർച്ചർ എറാൻഡ്"] == "प्रस्थान कार्य"
    assert mal_hin["യു.എൻ."] == "संयुक्त राष्ट्र (यू.एन.)"
    assert mal_hin["സി.പി.എസ്.എസ്."] == "सी.पी.एस.एस."
    assert mal_hin["എസ് എസ്"] == "एस.एस."

    # Verify mask & restore round-trip on Malayalam sentence
    sent = "ഹോട്ടലിലെ ഫ്രണ്ട് ഓഫീസ് ഡിപ്പാർച്ചർ എറാൻഡ് കൈകാര്യം ചെയ്യുന്നു."
    masked, tag_map, matched = gm.mask_terms(sent, "mal", "hin")
    assert tag_map, "Expected Malayalam glossary terms to be masked"
    assert "ഫ്രണ്ട് ഓഫീസ്" in matched
    assert "ഡിപ്പാർച്ചർ എറാൻഡ്" in matched
    restored, all_found = gm.restore_terms(masked, tag_map)
    assert all_found is True
    assert "फ्रंट ऑफिस" in restored
    assert "प्रस्थान कार्य" in restored

    # Verify via OfflineEnhancer
    enhancer = OfflineEnhancer()
    off_mal_hin = enhancer.get_glossary("hin", source_lang="mal")
    assert len(off_mal_hin) == 37
    assert off_mal_hin["ഫ്രണ്ട് ഓഫീസ്"] == "फ्रंट ऑफिस"
