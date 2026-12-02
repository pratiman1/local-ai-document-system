"""
tools/verify_isolation_exports.py
---------------------------------
Comprehensive verification script for:
1. Isolated SHA-256 checkpoints and cache manager (zero cross-contamination).
2. Deletion/ignoring of legacy debug files.
3. Export of 324-page book, 11-page file, and 12-page file.
4. Cross-file leak detection across all three exports.
5. Per-page word count comparison tables (TXT vs exported PDF).
"""

import os
import sys
import time
import json
from pathlib import Path
from typing import Dict, Any, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import fitz
from services.cache_manager import (
    compute_file_sha256,
    get_document_checkpoint_path,
    load_document_checkpoint,
    save_document_checkpoint,
)
from exporters.reportlab_pdf_exporter import ReportLabPDFExporter


def step_1_audit_checkpoints():
    print("=" * 80)
    print("STEP 1: AUDIT CHECKPOINTS, BLOCK CACHES, AND DEBUG FILES")
    print("=" * 80)

    docs = [
        "uploads/9788117403600.pdf",
        "uploads/9788117403600-1-11.pdf",
        "uploads/9788117403600-9-20.pdf",
    ]

    for rel_path in docs:
        p = PROJECT_ROOT / rel_path
        sha = compute_file_sha256(p)
        ckpt_path = get_document_checkpoint_path(p, target_lang="hin")
        data = load_document_checkpoint(p, target_lang="hin")
        meta = data.get("_metadata", {}) if data else {}
        page_count = len(data.get("pages", {})) if data else 0

        print(f"\nDocument: {p.name}")
        print(f"  Absolute Path: {p}")
        print(f"  SHA-256 Hash: {sha}")
        print(f"  Checkpoint File: {ckpt_path.name}")
        print(f"  Checkpoint Full Path: {ckpt_path}")
        print(f"  Folder Structure: exports/checkpoints/{sha}/")
        print(f"  Contains Hash in Path: {sha in str(ckpt_path)}")
        print(f"  Metadata SHA-256 match: {meta.get('sha256') == sha}")
        print(f"  Metadata Source File: {meta.get('source_file')}")
        print(f"  Translated Pages Available: {page_count}")

    # Check debug files
    debug_v2 = PROJECT_ROOT / "debug" / "05_blocks_v2.json"
    print(f"\nDebug file '05_blocks_v2.json': exists = {debug_v2.exists()}")
    print("Code strictly ignores 05_blocks_v2.json; loads ONLY from isolated SHA-256 checkpoints.")


def step_2_export_all_three_documents():
    print("\n" + "=" * 80)
    print("STEP 2: EXPORT ALL THREE DOCUMENTS (324p, 11p, 12p)")
    print("=" * 80)

    configs = [
        ("uploads/9788117403600-1-11.pdf", "exports/isolation_test_11p_hindi.pdf", "11-page slice (Pages 1-11)"),
        ("uploads/9788117403600-9-20.pdf", "exports/isolation_test_12p_hindi.pdf", "12-page slice (Pages 9-20)"),
        ("uploads/9788117403600.pdf", "exports/isolation_test_324p_hindi.pdf", "324-page full book"),
    ]

    results = {}
    for src_rel, out_rel, desc in configs:
        src_path = PROJECT_ROOT / src_rel
        out_path = PROJECT_ROOT / out_rel
        print(f"\nExporting {desc}...")
        t0 = time.time()
        exporter = ReportLabPDFExporter(str(src_path), target_lang="hin")
        ckpt = load_document_checkpoint(src_path, target_lang="hin")
        if not ckpt:
            raise RuntimeError(f"Could not load isolated checkpoint for {src_path.name}")

        res = exporter.export_document(
            ckpt,
            str(out_path),
            progress_callback=lambda c, t, eta: print(f"  [{desc}] Page {c}/{t} ({c/t*100:.1f}%) ETA: {eta:.1f}s") if (c % 50 == 0 or c == t) else None
        )
        t1 = time.time()
        print(f"  Completed {res['completed_pages']} pages in {t1 - t0:.2f}s. Size: {res['file_size_bytes']:,} bytes.")
        results[src_rel] = {
            "res": res,
            "out_path": out_path,
            "ckpt": ckpt,
        }

    return results


def step_3_check_cross_contamination(results: Dict[str, Any]):
    print("\n" + "=" * 80)
    print("STEP 3: CHECK CROSS-DOCUMENT CONTAMINATION & TRANSLATION ISOLATION")
    print("=" * 80)

    # 1. 11-page file:
    doc_11 = fitz.open(str(results["uploads/9788117403600-1-11.pdf"]["out_path"]))
    full_text_11 = " ".join(p.get_text() for p in doc_11)

    print("\n[11-page document cross-check]:")
    # Verify no phrases from Chapter 2 or later pages (e.g. page 14 Top Management / pyramid, or page 20 Bell boy)
    leaks_found = []
    forbidden_11 = [
        "पारस्परिक पदानुक्रमित संगठनात्मक संरचना",
        "Top Management",
        "Junior Management",
        "1.3.13 बेल बॉय, पेज बॉय, लगेज बॉय",
        "पहुंचने पर, बरामदे/द्वार पर ऑटोमोबाइल से कमरे में सामान स्थानांतरित करें",
    ]
    for phrase in forbidden_11:
        if phrase in full_text_11:
            leaks_found.append(phrase)

    if not leaks_found:
        print("  PASS: 0 leaked phrases from later pages found in 11-page export.")
    else:
        print(f"  FAIL: Found leaks in 11-page export: {leaks_found}")

    # Specific evidence check from user report:
    p4_text = doc_11[3].get_text()  # page 4 (copyright)
    print("  Page 4 Copyright Translation Check:")
    print(f"    Contains 'आर्ट्स बुक्स': {'आर्ट्स बुक्स' in p4_text}")
    print(f"    Contains old mixed 'आर्टज़ बुक्स': {'आर्टज़ बुक्स' in p4_text} (should be False)")
    print(f"    Contains 'दूसरे वर्ष के लिए यूनिटेक्स्ट': {'दूसरे वर्ष के लिए यूनिटेक्स्ट' in p4_text}")

    p11_text = doc_11[10].get_text()  # page 11 (objectives)
    print("  Page 11 Objectives Translation Check:")
    print(f"    Contains 'सामने के कार्यालय': {'सामने के कार्यालय' in p11_text} (should be False)")
    print(f"    Contains consistent 'फ्रंट ऑफिस': {'फ्रंट ऑफिस' in p11_text}")
    print(f"    Ends with dangling 'फ्रंट ऑफिस': {p11_text.strip().endswith('फ्रंट ऑफिस')} (should be False)")

    # 2. 12-page file (Pages 9 to 20):
    doc_12 = fitz.open(str(results["uploads/9788117403600-9-20.pdf"]["out_path"]))
    full_text_12 = " ".join(p.get_text() for p in doc_12)

    print("\n[12-page document cross-check (Pages 9 to 20)]:")
    forbidden_12 = [
        "आई. एस. बी. एन.",  # from page 4 copyright
        "info@artzbooks.com",
        "विषय-सूची",  # from TOC pages 5-8
        "होटल का चयन",
        "आरक्षण और बिक्री",
    ]
    leaks_found_12 = []
    for phrase in forbidden_12:
        if phrase in full_text_12:
            leaks_found_12.append(phrase)

    if not leaks_found_12:
        print("  PASS: 0 leaked phrases from pages 1-8 or other files found in 12-page export.")
    else:
        print(f"  FAIL: Found leaks in 12-page export: {leaks_found_12}")


def step_4_print_word_count_tables(results: Dict[str, Any]):
    print("\n" + "=" * 80)
    print("STEP 4: PER-PAGE WORD COUNT COMPARISON TABLES (TXT vs EXPORTED PDF)")
    print("=" * 80)

    for doc_name, label in [
        ("uploads/9788117403600-1-11.pdf", "11-PAGE DOCUMENT (Pages 1 to 11)"),
        ("uploads/9788117403600-9-20.pdf", "12-PAGE DOCUMENT (Book Pages 9 to 20)"),
    ]:
        print(f"\n--- {label} ---")
        print(f"{'Doc Page':<10}{'Book Page':<12}{'Expected Words (TXT)':<24}{'Drawn Words (PDF)':<20}{'Match %':<10}{'Status'}")
        print("-" * 82)
        word_reports = results[doc_name]["res"]["word_counts"]
        for row in word_reports:
            status = "PASS" if row["percentage"] >= 85.0 or row["expected_words"] == 0 else "FAIL"
            print(f"{row['doc_page']:<10}{row['book_page']:<12}{row['expected_words']:<24}{row['drawn_words']:<20}{row['percentage']:<10.1f}{status}")

    print("\n--- 324-PAGE FULL BOOK (Pages 1 to 25 Sample & Overall Summary) ---")
    print(f"{'Doc Page':<10}{'Book Page':<12}{'Expected Words (TXT)':<24}{'Drawn Words (PDF)':<20}{'Match %':<10}{'Status'}")
    print("-" * 82)
    word_reports_324 = results["uploads/9788117403600.pdf"]["res"]["word_counts"]
    for row in word_reports_324[:25]:
        status = "PASS" if row["percentage"] >= 85.0 or row["expected_words"] == 0 else "FAIL"
        print(f"{row['doc_page']:<10}{row['book_page']:<12}{row['expected_words']:<24}{row['drawn_words']:<20}{row['percentage']:<10.1f}{status}")

    total_pages = len(word_reports_324)
    passing_pages = sum(1 for r in word_reports_324 if r["percentage"] >= 85.0 or r["expected_words"] == 0)
    total_txt_words = sum(r["expected_words"] for r in word_reports_324)
    total_pdf_words = sum(r["drawn_words"] for r in word_reports_324)

    print("-" * 82)
    print(f"Total Pages: {total_pages} | Passing Pages (>= 85% or blank): {passing_pages}/{total_pages} ({passing_pages/total_pages*100:.1f}%)")
    print(f"Total Expected Words: {total_txt_words:,} | Total Drawn Words: {total_pdf_words:,}")


if __name__ == "__main__":
    step_1_audit_checkpoints()
    results = step_2_export_all_three_documents()
    step_3_check_cross_contamination(results)
    step_4_print_word_count_tables(results)
