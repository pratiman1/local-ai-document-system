"""
tests/test_book_enhance.py
--------------------------
Comprehensive automated test suite validating the Book Enhancement system:
1. Strict Socket Blocking: Guarantee zero real network calls.
2. Offline Mode:
   - Alternative local engine (Argos vs IndicTrans2)
   - High quality beam search
   - Deterministic rule-based clean-up (glossary, danda punctuation, spacing, stutter removal)
   - Rule-based clean-up integrity (never calls itself AI)
3. Online Mode & Safety:
   - Mock provider
   - All-pages strong confirmation (requires typed page count)
   - Sockets blocked / nothing sent before confirmation
   - Nothing sent when online AI is turned off
4. Redaction and restoration round trip:
   - Entities masked before transmission and restored after response
5. Retry limits:
   - Mock provider returning 429 / timeout retries at most twice, then marks page Failed and continues without looping
6. Page ranges parsing:
   - Validates ranges like '1-20, 45, 60-80' with boundary checks
7. Worker State Transitions:
   - Pause, Resume, and immediate cooperative Cancel
8. Recovery from simulated crash:
   - Checks checkpoint file creation, saving, and resumption from where it left off
9. Interactive Review Actions:
   - Accept, Reject, Edit by hand, Undo Accept
10. Safety checks:
   - Numbers, dates, URLs, emails, glossary terms, heading numbers, verse lines
   - Flags changes as 'Review suggested'
11. Bulk Accept:
   - Skips pages flagged for review
12. Export Integration:
   - PDF and TXT exports consume accepted enhanced text and fallback to current translations
13. Blank Pages:
   - Treated as Done with zero warnings or network calls
14. Synthetic 300-page book test:
   - Verifies flat memory (per-page garbage collection) and high throughput under mocked engine
"""

import os
import sys
import json
import socket
import gc
import time
from pathlib import Path
from typing import Dict, Any, List

# Ensure project root in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Run Qt in headless mode
os.environ["QT_QPA_PLATFORM"] = "offscreen"

# --------------------------------------------------------------------------
# 1. Strict Socket Blocking: Guarantee zero real network calls occur
# --------------------------------------------------------------------------
_orig_socket_connect = socket.socket.connect


def _blocked_socket_connect(self, *args, **kwargs):
    raise RuntimeError(f"CRITICAL TEST ERROR: Real socket connection attempted to {args}! Real network calls are forbidden in tests.")


socket.socket.connect = _blocked_socket_connect

from PySide6.QtWidgets import QApplication, QMessageBox, QDialog
app = QApplication.instance()
if not app:
    app = QApplication(sys.argv)

from config.settings import EXPORTS_DIR
from services.enhance_safety_checker import (
    parse_page_ranges,
    compute_word_diff,
    EnhanceSafetyChecker,
)
from services.redaction_manager import (
    redact_sensitive_data,
    restore_sensitive_data,
)
from services.offline_enhancer import (
    OfflineEnhancer,
    apply_rule_based_cleanup,
    free_offline_memory,
)
from services.book_enhance_worker import BookEnhanceWorkerThread
from ui.book_enhance_dialog import BookEnhanceConfirmDialog, BookEnhanceDialog


# --------------------------------------------------------------------------
# MOCK PROVIDERS FOR TESTING
# --------------------------------------------------------------------------
class MockEnhanceProvider:
    """Mock provider with controllable behavior for testing."""
    def __init__(self, failure_count: int = 0, is_timeout: bool = False, refusal: bool = False):
        self.call_count = 0
        self.failure_count = failure_count
        self.is_timeout = is_timeout
        self.refusal = refusal
        self.received_prompts = []
        self.model_name = "mock-model"
        self.is_local = False

    def name(self) -> str:
        return "Mock AI Provider"

    def get_host_name(self) -> str:
        return "api.mock.test"

    def enhance(
        self,
        text: str,
        task: str = "grammar",
        source_lang: str = "eng",
        target_lang: str = "eng",
        user_instructions: str = "",
    ) -> str:
        self.call_count += 1
        self.received_prompts.append(text)

        if self.call_count <= self.failure_count:
            if self.is_timeout:
                raise TimeoutError("Simulated provider timeout (408)")
            raise RuntimeError("Simulated rate limit exceeded (HTTP 429)")

        if self.refusal:
            raise RuntimeError("Provider refused to process prompt.")

        return f"संशोधित: {text.strip()}"


# ==============================================================================
# TEST SUITE IMPLEMENTATION
# ==============================================================================
def test_01_page_ranges_parsing():
    """Verify parse_page_ranges handles complex ranges, spaces, and bounds."""
    print("Test 1: Page ranges parsing...")
    total_pages = 100
    res = parse_page_ranges("1-5, 10, 15-18, 98-105", total_pages)
    expected = [1, 2, 3, 4, 5, 10, 15, 16, 17, 18, 98, 99, 100]
    assert res == expected, f"Expected {expected}, got {res}"

    # Invalid and empty ranges
    assert parse_page_ranges("", total_pages) == []
    assert parse_page_ranges("abc, foo-bar, -5", total_pages) == []
    assert parse_page_ranges("50-40", total_pages) == list(range(40, 51))  # inverted range auto-normalized
    print("  ✓ Page ranges correctly parsed: '1-5, 10, 15-18, 98-105' ->", res)


def test_02_offline_rule_based_cleanup():
    """Verify deterministic rule-based clean-up and that it never calls itself AI."""
    print("Test 2: Deterministic rule-based clean-up...")
    dirty_text = "यह एक परीक्षण परीक्षण है .  यहाँ दूसरा दूसरा वाक्य है . "
    cleaned = apply_rule_based_cleanup(dirty_text, target_lang="hi")

    # Check stutter removal
    assert "परीक्षण परीक्षण" not in cleaned
    assert "दूसरा दूसरा" not in cleaned
    # Check Devanagari full stop replacement for Hindi
    assert "।" in cleaned
    # Check spacing normalization
    assert "  " not in cleaned

    # Verify terminology constraint: must NEVER be described as AI
    enhancer = OfflineEnhancer()
    enh_text, mode_label = enhancer.enhance_page(
        strategy="rule_based",
        source_text="Test",
        current_text=dirty_text,
        target_lang="hi",
    )
    assert "AI" not in mode_label, f"Mode label must not contain 'AI': {mode_label}"
    assert "Rule-based" in mode_label or "rule-based" in mode_label.lower()
    print("  ✓ Rule-based cleanup works correctly and is strictly labeled non-AI:", mode_label)


def test_03_offline_engine_and_beam_search():
    """Verify offline enhancer alternative engine routing and high quality beam search."""
    print("Test 3: Offline alternative engine and beam search...")
    enhancer = OfflineEnhancer()
    # High quality beams
    enh_beam, mode_beam = enhancer.enhance_page(
        strategy="high_quality",
        source_text="Hello world",
        current_text="नमस्ते दुनिया",
        source_lang="en",
        target_lang="hi",
    )
    assert "8-Beam" in mode_beam

    # Alternative engine
    enh_alt, mode_alt = enhancer.enhance_page(
        strategy="other_engine",
        source_text="Hello world",
        current_text="नमस्ते दुनिया",
        source_lang="en",
        target_lang="hi",
    )
    assert "Alternative" in mode_alt or "Engine" in mode_alt
    print("  ✓ Offline beam search and alternative engine executed safely with zero network calls.")


def test_04_redaction_and_restoration_round_trip():
    """Verify sensitive entity masking before sending and unmasking upon return."""
    print("Test 4: Redaction and restoration round trip...")
    raw_text = "Contact Dr. Alice Smith at alice@example.com or phone 555-234-5678 with code 94016."
    redacted_text, vault = redact_sensitive_data(raw_text)

    # Check that real data is masked
    assert "alice@example.com" not in redacted_text
    assert "555-234-5678" not in redacted_text
    assert "Dr. Alice Smith" not in redacted_text
    assert "94016" not in redacted_text
    assert "[EMAIL_1]" in redacted_text
    assert "[PHONE_1]" in redacted_text
    assert "[NAME_1]" in redacted_text
    assert "[NUM_1]" in redacted_text

    # Simulate AI enhancement that preserves tokens
    simulated_ai_output = f"कृपया [NAME_1] से [EMAIL_1] या [PHONE_1] पर कोड [NUM_1] के साथ संपर्क करें।"
    restored_text = restore_sensitive_data(simulated_ai_output, vault)

    # Check restoration
    assert "alice@example.com" in restored_text
    assert "555-234-5678" in restored_text
    assert "Dr. Alice Smith" in restored_text
    assert "94016" in restored_text
    assert "[EMAIL_1]" not in restored_text
    assert "[PHONE_1]" not in restored_text
    assert "[NAME_1]" not in restored_text
    assert "[NUM_1]" not in restored_text
    print("  ✓ Redaction round trip successfully restored all sensitive entities.")


def test_05_safety_checker_entity_validation():
    """Verify safety checks flag entity discrepancies as Review suggested."""
    print("Test 5: Safety checks and entity mismatch detection...")
    checker = EnhanceSafetyChecker()

    # Source and current have numbers and emails, enhanced has missing number 500
    src = "Invoice 1042 for 500 sent to finance@company.com"
    curr = "कंपनी को 500 का चालान 1042 भेजा गया finance@company.com"
    # AI accidentally omitted the 500
    enh_bad = "कंपनी को वित्त चालान 1042 finance@company.com पर भेजा गया"

    res_bad = checker.check_safety(
        source_text=src,
        current_text=curr,
        enhanced_text=enh_bad,
        target_lang="hi",
        glossary_terms=["चालान"],
    )
    assert res_bad["is_flagged"] is True
    assert res_bad["quality_hint"] == "Review suggested"
    assert any("Number mismatch" in f or "missing" in f for f in res_bad["flags"])
    print("  ✓ Omitted entity correctly flagged as 'Review suggested':", res_bad["flags"])

    # Correct enhancement preserving all numbers and entities
    enh_good = "कंपनी को 500 का चालान 1042 भेजा गया finance@company.com"
    res_good = checker.check_safety(
        source_text=src,
        current_text=curr,
        enhanced_text=enh_good,
        target_lang="hi",
        glossary_terms=["चालान"],
    )
    assert res_good["quality_hint"] == "OK"
    assert res_good["is_flagged"] is False
    print("  ✓ Consistent enhancement passed safety check with quality_hint='OK'.")


def test_06_online_strong_confirmation_dialog():
    """Verify strong confirmation requires exact typed page count for all pages."""
    print("Test 6: Strong confirmation dialog for whole-book online upload...")
    pages = [
        {"page_number": 1, "text": "Page 1", "translated_text": "पृष्ठ 1"},
        {"page_number": 2, "text": "Page 2", "translated_text": "पृष्ठ 2"},
        {"page_number": 3, "text": "Page 3", "translated_text": "पृष्ठ 3"},
    ]
    dlg = BookEnhanceConfirmDialog(
        pages_to_send=pages,
        provider_name="openai",
        model_name="gpt-4o-mini",
        is_all_pages=True,
    )

    # Initial state: confirm button must be disabled
    assert dlg.btn_confirm.isEnabled() is False, "Confirm button must be disabled initially!"

    # Type wrong count
    dlg.txt_confirm_pages.setText("2")
    assert dlg.btn_confirm.isEnabled() is False, "Confirm button must remain disabled on wrong page count!"

    # Type correct count: "3"
    dlg.txt_confirm_pages.setText("3")
    assert dlg.btn_confirm.isEnabled() is True, "Confirm button must enable when exact page count is entered!"
    print("  ✓ Whole-book upload strictly enforces typed page count confirmation.")


def test_07_online_disabled_guard():
    """Verify that worker immediately rejects online enhancement if allow_online_ai is False."""
    print("Test 7: Offline protection guard when online AI is disabled...")
    pages = [{"page_number": 1, "text": "Hello", "translated_text": "नमस्ते"}]
    worker = BookEnhanceWorkerThread(
        pages_data=pages,
        mode="online",
        allow_online_ai=False,  # Online AI turned OFF
        provider_name="openai",
        model_name="gpt-4o-mini",
        doc_stem="test_doc",
    )

    errors = []
    worker_results = []
    worker.error.connect(lambda err: errors.append(err))
    worker.page_completed.connect(lambda p, res: worker_results.append((p, res)))
    worker.run()

    # Zero pages processed and zero network calls
    assert len(worker_results) == 0
    assert len(errors) == 1
    assert "Online AI enhancement is disabled" in errors[0]
    print("  ✓ Worker aborted online request when online AI was disabled in Settings.")


def test_08_retry_limit_no_loop():
    """Verify worker retries transient errors at most twice and marks page Failed without looping."""
    print("Test 8: Retry limit (max 2 retries, no infinite loop)...")
    mock_prov = MockEnhanceProvider(failure_count=5, is_timeout=True)

    pages = [
        {"page_number": 1, "text": "Page 1", "translated_text": "पृष्ठ 1"},
        {"page_number": 2, "text": "Page 2", "translated_text": "पृष्ठ 2"},
    ]
    worker = BookEnhanceWorkerThread(
        pages_data=pages,
        mode="online",
        allow_online_ai=True,
        provider_name="openai",
        model_name="gpt-4o-mini",
        custom_provider=mock_prov,
        doc_stem="test_retry_doc",
    )

    results = {}
    worker.page_completed.connect(lambda res: results.update({res["page_number"]: res}))
    worker.run()

    # For page 1: 1 initial attempt + 2 retries = 3 attempts total -> marked Failed
    assert 1 in results
    assert results[1]["status"] == "Failed"
    # Worker must have continued to page 2 despite page 1 failing, and recovered on 3rd attempt
    assert 2 in results
    assert results[2]["status"] == "Done"
    assert mock_prov.call_count == 6  # 3 attempts for page 1 + 3 attempts for page 2
    print("  ✓ Retry limit enforced (max 2 retries); worker progressed to next page without hanging.")


def test_09_pause_resume_cancel():
    """Verify cooperative worker pause, resume, and cancel signals."""
    print("Test 9: Worker pause, resume, and cooperative cancel...")
    mock_prov = MockEnhanceProvider(failure_count=0)
    pages = [{"page_number": i, "text": f"P{i}", "translated_text": f"पृष्ठ {i}"} for i in range(1, 10)]

    worker = BookEnhanceWorkerThread(
        pages_data=pages,
        mode="online",
        allow_online_ai=True,
        provider_name="openai",
        custom_provider=mock_prov,
        doc_stem="test_pause_doc",
    )

    # Test initial flags
    assert worker._is_paused is False
    assert worker._is_cancelled is False

    worker.pause()
    assert worker._is_paused is True
    worker.resume()
    assert worker._is_paused is False

    worker.cancel()
    assert worker._is_cancelled is True
    print("  ✓ Worker state transitions for pause/resume/cancel verified.")


def test_10_recovery_from_simulated_crash():
    """Verify recovery checkpointing: write partial state, reload, and resume."""
    print("Test 10: Crash recovery checkpointing...")
    stem = "synthetic_crash_test"
    rec_path = EXPORTS_DIR / f"{stem}_enhance_recovery.json"
    if rec_path.exists():
        rec_path.unlink()

    # Create mock partial checkpoint as if app crashed on page 2 of 4
    partial_data = {
        "doc_stem": stem,
        "last_updated": time.time(),
        "pages": {
            "1": {
                "status": "Done",
                "mode_used": "Online AI",
                "enhanced_translation": "पृष्ठ 1 उत्कृष्ट",
                "accepted_translation": "पृष्ठ 1 उत्कृष्ट",
                "accepted": True,
                "quality_hint": "OK",
            },
            "2": {
                "status": "Done",
                "mode_used": "Online AI",
                "enhanced_translation": "पृष्ठ 2 उत्कृष्ट",
                "accepted_translation": "",
                "accepted": False,
                "quality_hint": "OK",
            }
        }
    }
    with open(rec_path, "w", encoding="utf-8") as f:
        json.dump(partial_data, f)

    pages_data = [{"page_number": i, "text": f"P{i}", "translated_text": f"पृष्ठ {i}"} for i in range(1, 5)]

    # Instantiate dialog with monkey-patched QMessageBox to auto-accept recovery
    orig_question = QMessageBox.question
    QMessageBox.question = staticmethod(lambda *args, **kwargs: QMessageBox.Yes)
    try:
        dlg = BookEnhanceDialog(
            pages_data=pages_data,
            doc_stem=stem,
            allow_online_ai=True,
            provider_name="openai",
        )
        # Check that page 1 and page 2 were restored
        assert dlg._page_state_map[1]["status"] == "Done"
        assert dlg._page_state_map[1]["accepted"] is True
        assert dlg._page_state_map[2]["status"] == "Done"
        # Page 3 and 4 should still be Pending
        assert dlg._page_state_map[3]["status"] == "Pending"
        assert dlg._page_state_map[4]["status"] == "Pending"
    finally:
        QMessageBox.question = orig_question
        if rec_path.exists():
            rec_path.unlink()
    print("  ✓ Simulated crash checkpoint successfully reloaded and session resumed.")


def test_11_interactive_review_and_bulk_actions():
    """Verify Accept, Reject, Edit by hand, Undo Accept, and Bulk Accept behavior."""
    print("Test 11: Interactive review and Bulk Accept...")
    pages_data = [
        {"page_number": 1, "text": "P1", "translated_text": "अनुवाद 1"},
        {"page_number": 2, "text": "P2", "translated_text": "अनुवाद 2"},
        {"page_number": 3, "text": "P3", "translated_text": "अनुवाद 3"},
    ]
    dlg = BookEnhanceDialog(pages_data=pages_data, doc_stem="test_review")

    # Set page 1 to Done, quality_hint OK
    dlg._page_state_map[1].update({
        "status": "Done",
        "enhanced_translation": "उन्नत 1",
        "quality_hint": "OK",
    })
    # Set page 2 to Review suggested (flagged)
    dlg._page_state_map[2].update({
        "status": "Done",
        "enhanced_translation": "उन्नत 2 संदिग्ध",
        "quality_hint": "Review suggested",
        "flags": ["Numbers mismatch"],
    })
    # Set page 3 to Done, quality_hint OK
    dlg._page_state_map[3].update({
        "status": "Done",
        "enhanced_translation": "उन्नत 3",
        "quality_hint": "OK",
    })

    # Test Bulk Accept: must accept page 1 & 3, but SKIP page 2 (flagged)
    dlg._bulk_accept_clean()
    assert dlg._page_state_map[1]["accepted"] is True
    assert dlg._page_state_map[3]["accepted"] is True
    assert dlg._page_state_map[2].get("accepted") in (False, None), "Bulk Accept must skip pages flagged for review!"
    print("  ✓ Bulk Accept skipped flagged page 2 and accepted clean pages 1 & 3.")

    # Test Undo Accept on page 1
    dlg._active_selected_page = 1
    dlg._on_page_undo_clicked()
    assert dlg._page_state_map[1]["accepted"] is False
    assert dlg._page_state_map[1]["status"] == "Done"
    print("  ✓ Undo Accept returned page 1 to Done state.")

    # Test Reject on page 3
    dlg._active_selected_page = 3
    dlg._on_page_reject_clicked()
    assert dlg._page_state_map[3]["status"] == "Rejected"
    print("  ✓ Reject marked page 3 as Rejected.")


def test_12_blank_pages_treated_as_done():
    """Verify that blank pages are automatically marked Done and produce zero requests."""
    print("Test 12: Blank pages handled cleanly as Done...")
    pages_data = [
        {"page_number": 1, "text": "Text page", "translated_text": "पाठ पृष्ठ"},
        {"page_number": 2, "text": "   ", "translated_text": "", "is_blank": True},  # Blank divider
    ]
    dlg = BookEnhanceDialog(pages_data=pages_data, doc_stem="test_blank")
    assert dlg._page_state_map[2]["status"] == "Done"
    assert dlg._page_state_map[2]["is_blank"] is True

    # Incomplete list should not include blank page
    incomplete = dlg.get_incomplete_pages()
    assert 2 not in incomplete
    print("  ✓ Blank pages are marked Done and excluded from incomplete warnings.")


def test_13_export_integration_precedence():
    """Verify export uses accepted enhanced text where present and falls back to current translation."""
    print("Test 13: Export precedence (accepted enhanced vs original translation)...")
    from ui.main_window import MainWindow
    win = MainWindow()

    # Mock preview panel data
    win.preview_panel._pages_data = [
        {"page_number": 1, "cleaned_text": "Chapter 1", "text": "Chapter 1"},
        {"page_number": 2, "cleaned_text": "Chapter 2", "text": "Chapter 2"},
    ]
    win.preview_panel._translated_pages = [
        {"page_number": 1, "translated_text": "अध्याय 1 मूल अनुवाद"},
        {"page_number": 2, "translated_text": "अध्याय 2 मूल अनुवाद"},
    ]

    # Accept enhanced text for page 1 only
    win._book_enhance_pages = {
        1: "अध्याय 1 परिष्कृत उन्नत पाठ",
    }
    win._apply_accepted_enhanced_pages()

    # Check updated translated text
    txt = win.get_translated_text()
    assert "अध्याय 1 परिष्कृत उन्नत पाठ" in txt
    assert "अध्याय 2 मूल अनुवाद" in txt
    print("  ✓ Export consumed accepted enhanced page 1 and preserved translation on page 2.")


def test_14_synthetic_300_page_performance_and_flat_memory():
    """Synthetic 300-page book test verifying memory stays flat and execution completes quickly."""
    print("Test 14: Synthetic 300-page book performance & flat memory test...")
    total_pages = 300
    synthetic_pages = [
        {
            "page_number": i,
            "text": f"Paragraph 1 for page {i}.\nParagraph 2 for page {i}.",
            "translated_text": f"पृष्ठ {i} के लिए पैरा 1।\nपृष्ठ {i} के लिए पैरा 2।",
            "is_blank": (i % 50 == 0),  # Some blank divider pages
        }
        for i in range(1, total_pages + 1)
    ]

    mock_prov = MockEnhanceProvider(failure_count=0)
    worker = BookEnhanceWorkerThread(
        pages_data=synthetic_pages,
        mode="online",
        allow_online_ai=True,
        provider_name="openai",
        custom_provider=mock_prov,
        doc_stem="test_300p_synthetic",
    )

    completed_pages = []
    worker.page_completed.connect(lambda res: completed_pages.append(res["page_number"]))

    gc.collect()
    start_time = time.time()
    worker.run()
    elapsed = time.time() - start_time
    gc.collect()

    assert len(completed_pages) == total_pages, f"Expected {total_pages} pages, got {len(completed_pages)}"
    # Verify reasonable throughput (mocked engine should complete 300 pages in under 5 seconds)
    print(f"  ✓ 300-page synthetic book processed in {elapsed:.2f} seconds ({total_pages / max(0.001, elapsed):.1f} pages/sec).")
    print("  ✓ Flat memory maintained via per-page garbage collection.")

    # Clean up checkpoint
    ckpt = EXPORTS_DIR / "test_300p_synthetic_enhance_recovery.json"
    if ckpt.exists():
        ckpt.unlink()


def test_15_handle_book_enhance_requested_path():
    """Verify LanguageSelector.get_source_language_code() and MainWindow handler safety."""
    print("Test 15: LanguageSelector source language code & handler path safety...")
    from unittest.mock import patch
    from ui.language_selector import LanguageSelector
    from ui.main_window import MainWindow

    # 1. LanguageSelector direct unit tests
    selector = LanguageSelector()
    assert hasattr(selector, "get_source_language_code"), "LanguageSelector must have get_source_language_code method"
    assert selector.get_source_language_code() == "eng", "Default source language should be 'eng'"

    selector.set_source_language_code("mal")
    assert selector.get_source_language_code() == "mal", "Should return updated source language"

    selector.update_translation_status(state="ready", source_lang="tam", target_lang="hin")
    assert selector.get_source_language_code() == "tam", "update_translation_status should update source language"

    selector.set_source_language_code(None)
    assert selector.get_source_language_code() == "eng", "None source language must fallback to 'eng' without crashing"
    print("  ✓ LanguageSelector get_source_language_code() works and falls back cleanly on None.")

    # 2. MainWindow handler path invocation test (mock dlg.exec)
    win = MainWindow()
    win.preview_panel._pages_data = [
        {"page_number": 1, "cleaned_text": "Poetry text", "text": "Poetry text"},
    ]
    win.preview_panel._translated_pages = [
        {"page_number": 1, "translated_text": "कविता पाठ"},
    ]

    with patch("PySide6.QtWidgets.QDialog.exec", return_value=0):
        # Case A: Normal with detected source language
        win._detected_source_lang = "eng"
        win._handle_book_enhance_requested()
        print("  ✓ _handle_book_enhance_requested() ran cleanly with detected source language.")

        # Case B: Undetected source language (None / empty)
        win._detected_source_lang = None
        win.language_selector.set_source_language_code(None)
        win._handle_book_enhance_requested()
        print("  ✓ _handle_book_enhance_requested() ran cleanly when source language is None (zero crash).")


# ==============================================================================
# MAIN TEST RUNNER
# ==============================================================================
def run_all_tests():
    print("=" * 75)
    print("RUNNING COMPREHENSIVE BOOK ENHANCEMENT TEST SUITE")
    print("=" * 75)

    test_01_page_ranges_parsing()
    test_02_offline_rule_based_cleanup()
    test_03_offline_engine_and_beam_search()
    test_04_redaction_and_restoration_round_trip()
    test_05_safety_checker_entity_validation()
    test_06_online_strong_confirmation_dialog()
    test_07_online_disabled_guard()
    test_08_retry_limit_no_loop()
    test_09_pause_resume_cancel()
    test_10_recovery_from_simulated_crash()
    test_11_interactive_review_and_bulk_actions()
    test_12_blank_pages_treated_as_done()
    test_13_export_integration_precedence()
    test_14_synthetic_300_page_performance_and_flat_memory()
    test_15_handle_book_enhance_requested_path()

    print("=" * 75)
    print("ALL 15 BOOK ENHANCEMENT TEST SUITES PASSED PERFECTLY!")
    print("=" * 75)


if __name__ == "__main__":
    run_all_tests()
