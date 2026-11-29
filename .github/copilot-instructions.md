# Copilot code review instructions

## Project context
- This repository contains a Python multilingual document-processing application.
- The primary desktop interface uses PySide6/Qt.
- `app.py` is a Streamlit prototype/entry point; `main.py` launches the PySide6 desktop application.
- PDF extraction uses PyMuPDF. TXT export must preserve UTF-8 multilingual text.

## Review priorities
1. Flag regressions in PDF extraction, page counts, empty/corrupt PDF handling, and file cleanup.
2. Check that uploaded documents and extracted content remain local; do not introduce network uploads or telemetry without explicit product approval.
3. Check path handling and file operations for cross-platform compatibility (macOS, Windows, Linux).
4. Preserve UTF-8 output for Hindi, Tamil, and other supported scripts.
5. Check Qt widget state, signal/slot behavior, offscreen test compatibility, and resource cleanup.
6. Check dependency changes for supported Python versions and PySide6/PyMuPDF compatibility.
7. Never recommend committing API keys, credentials, user documents, generated exports, or local environment files.
8. Prefer focused changes and add/update tests for behavior changes.

## CI expectations
- The GitHub Actions workflow runs the existing test scripts on Python 3.10, 3.11, and 3.12.
- GUI tests must run with `QT_QPA_PLATFORM=offscreen`.
- Treat failing tests as blockers; do not claim a change is safe to merge without passing checks.
