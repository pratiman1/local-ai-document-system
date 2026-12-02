"""
scripts/verify_real_export_paths.py
-----------------------------------
Verifies Requirement 9:
1. Exports the 12-page file (9788117403600-9-20.pdf, book pages 9 to 20)
   via the real button code path: MainWindow._handle_export_pdf_requested(sync=True).
2. Reads back the exported PDF, extracts text from each page, and compares
   word count against the TXT word counts from 9788117403600-9-20_translated.txt.
   Asserts >= 85% match for each non-blank page.
3. Exports the 11-page file (9788117403600-1-11.pdf, book pages 1 to 11)
   via the exact same MainWindow._handle_export_pdf_requested(sync=True) code path.
4. Reads back the 11-page exported PDF, extracts text from each page, and compares
   word count against the checkpoint/TXT word count. Asserts >= 85% match.
5. Prints comparison tables for both documents.
"""

import os
import sys

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import json
import fitz
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from PySide6.QtWidgets import QApplication
from ui.main_window import MainWindow

TXT_USER_PATH = Path("/Users/apple/.gemini/antigravity/brain/74bd16c1-dbb7-4bc7-9e6e-a2a96d646742/.user_uploaded/media_1795971271238_11020211.txt")


def verify_12_page_export(app):
    print("=" * 80)
    print("TEST 1: EXPORT 12 PAGES (BOOK PAGES 9 TO 20) VIA REAL BUTTON CODE PATH")
    print("=" * 80)

    source_pdf = ROOT_DIR / "uploads" / "9788117403600-9-20.pdf"
    if not source_pdf.is_file():
        raise FileNotFoundError(f"Missing source PDF: {source_pdf}")

    out_pdf_path = ROOT_DIR / "exports" / "9788117403600-9-20_hindi_translated_book_v2.pdf"

    # Read user TXT
    with open(TXT_USER_PATH, "r", encoding="utf-8") as f:
        user_txt = f.read()

    txt_chunks = user_txt.split("--- Page Break ---")
    txt_word_counts = [len(c.strip().split()) for c in txt_chunks]
    print(f"Loaded {len(txt_chunks)} pages from TXT.")

    # Instantiate MainWindow
    win = MainWindow()
    win._current_pdf_path = str(source_pdf)
    win.preview_panel.clear()

    # Load checkpoint data for 9-20
    ckpt_path = ROOT_DIR / "exports" / "9788117403600_9_20_v2_checkpoint.json"
    with open(ckpt_path, "r", encoding="utf-8") as f:
        ckpt_data = json.load(f)["pages"]

    # Populate preview panel state as done by OCR/translation workflow
    pages_data = []
    trans_pages = []
    for idx in range(12):
        p_num = idx + 1
        book_p_num = idx + 9
        book_k = str(book_p_num)
        p_entry = ckpt_data.get(book_k, {})
        t_text = txt_chunks[idx].strip() if idx < len(txt_chunks) else p_entry.get("translated_text", "")
        blocks = p_entry.get("blocks", [])

        pages_data.append({
            "page_number": p_num,
            "text": p_entry.get("cleaned_text", ""),
            "cleaned_text": p_entry.get("cleaned_text", ""),
            "blocks": blocks,
        })
        trans_pages.append({
            "page_number": p_num,
            "translated_text": t_text,
            "translated_blocks": blocks,
            "blocks": blocks,
        })

    win.preview_panel._pages_data = pages_data
    win.preview_panel._translated_pages = trans_pages
    win.preview_panel.trans_editor.setPlainText(user_txt)
    win.preview_panel._is_dirty_trans = True

    print("\nTriggering MainWindow._handle_export_pdf_requested(sync=True)...")
    win._handle_export_pdf_requested(target_save_path=str(out_pdf_path), sync=True)

    if not out_pdf_path.is_file():
        raise RuntimeError(f"Exported PDF was not created at {out_pdf_path}")

    # Read back exported PDF
    doc = fitz.open(str(out_pdf_path))
    pdf_word_counts = []
    for i in range(len(doc)):
        p = doc[i]
        text = p.get_text()
        pdf_word_counts.append(len(text.split()))

    print(f"\nSuccessfully reconstructed {len(doc)} pages into PDF.\n")
    print(f"{'Page':<6} | {'Book Page':<10} | {'TXT Words':<10} | {'PDF Words':<10} | {'Match %':<10} | {'Status'}")
    print("-" * 65)

    all_passed = True
    for idx in range(12):
        txt_w = txt_word_counts[idx]
        pdf_w = pdf_word_counts[idx]
        book_p = idx + 9
        if txt_w == 0:
            pct = 100.0 if pdf_w == 0 else 0.0
            status = "PASS (blank)" if pdf_w == 0 else "FAIL"
        else:
            pct = round((pdf_w / txt_w) * 100.0, 1)
            status = "PASS" if pct >= 85.0 else "FAIL"
            if pct < 85.0:
                all_passed = False

        print(f"{idx+1:<6} | {book_p:<10} | {txt_w:<10} | {pdf_w:<10} | {pct:>7.1f}%  | {status}")

    assert all_passed, "One or more pages failed the >= 85% match requirement!"
    print("\n✓ 12-page export PASSED with all pages >= 85% match!")
    doc.close()


def verify_11_page_export(app):
    print("\n" + "=" * 80)
    print("TEST 2: EXPORT 11 PAGES (BOOK PAGES 1 TO 11) VIA REAL BUTTON CODE PATH")
    print("=" * 80)

    source_pdf = ROOT_DIR / "uploads" / "9788117403600-1-11.pdf"
    if not source_pdf.is_file():
        raise FileNotFoundError(f"Missing source PDF: {source_pdf}")

    out_pdf_path = ROOT_DIR / "exports" / "test_11p_exported_verified_v2.pdf"

    # Load 1-11 checkpoint
    ckpt_path = ROOT_DIR / "exports" / "9788117403600-1-11_hin_block_checkpoint.json"
    with open(ckpt_path, "r", encoding="utf-8") as f:
        ckpt_data = json.load(f)["pages"]

    txt_chunks = []
    txt_word_counts = []
    for idx in range(11):
        p_num = idx + 1
        entry = ckpt_data.get(str(p_num), {})
        tt = entry.get("translated_text", "").strip()
        txt_chunks.append(tt)
        txt_word_counts.append(len(tt.split()))

    full_txt = "\n\n--- Page Break ---\n\n".join(txt_chunks)

    # Instantiate MainWindow
    win = MainWindow()
    win._current_pdf_path = str(source_pdf)
    win.preview_panel.clear()

    pages_data = []
    trans_pages = []
    for idx in range(11):
        p_num = idx + 1
        entry = ckpt_data.get(str(p_num), {})
        blocks = entry.get("blocks", [])
        tt = txt_chunks[idx]

        pages_data.append({
            "page_number": p_num,
            "text": entry.get("cleaned_text", ""),
            "cleaned_text": entry.get("cleaned_text", ""),
            "blocks": blocks,
        })
        trans_pages.append({
            "page_number": p_num,
            "translated_text": tt,
            "translated_blocks": blocks,
            "blocks": blocks,
        })

    win.preview_panel._pages_data = pages_data
    win.preview_panel._translated_pages = trans_pages
    win.preview_panel.trans_editor.setPlainText(full_txt)
    win.preview_panel._is_dirty_trans = True

    print("\nTriggering MainWindow._handle_export_pdf_requested(sync=True) for 1-11 pages...")
    win._handle_export_pdf_requested(target_save_path=str(out_pdf_path), sync=True)

    if not out_pdf_path.is_file():
        raise RuntimeError(f"Exported PDF was not created at {out_pdf_path}")

    doc = fitz.open(str(out_pdf_path))
    pdf_word_counts = []
    for i in range(len(doc)):
        p = doc[i]
        text = p.get_text()
        pdf_word_counts.append(len(text.split()))

    print(f"\nSuccessfully reconstructed {len(doc)} pages into PDF.\n")
    print(f"{'Page':<6} | {'TXT Words':<10} | {'PDF Words':<10} | {'Match %':<10} | {'Status'}")
    print("-" * 52)

    all_passed = True
    for idx in range(11):
        txt_w = txt_word_counts[idx]
        pdf_w = pdf_word_counts[idx]
        if txt_w == 0:
            pct = 100.0 if pdf_w == 0 else 0.0
            status = "PASS (blank)" if pdf_w == 0 else "FAIL"
        else:
            pct = round((pdf_w / txt_w) * 100.0, 1)
            status = "PASS" if pct >= 85.0 else "FAIL"
            if pct < 85.0:
                all_passed = False

        print(f"{idx+1:<6} | {txt_w:<10} | {pdf_w:<10} | {pct:>7.1f}%  | {status}")

    assert all_passed, "One or more pages failed the >= 85% match requirement!"
    print("\n✓ 11-page export PASSED with all pages >= 85% match!")
    doc.close()


if __name__ == "__main__":
    app = QApplication.instance()
    if not app:
        app = QApplication(["-platform", "offscreen"])

    verify_12_page_export(app)
    verify_11_page_export(app)
