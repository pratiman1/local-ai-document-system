"""
tools/run_phase_a_b_c_test.py
-----------------------------
Driver script to run Phase A, Phase B, and Phase C on pages 2 to 10 of Front Office Management PDF:
1. Phase A: Extract clean TranslationUnits with <= 500 chars sentence chunking, exact bboxes, save to units.json.
2. Phase B: Batch translate units (batches of 4-8) with term/acronym protection, restore & verify, hindi_rules, quality checks.
3. Phase C: Rebuild layout with ReportLab PDF exporter, 0.5pt font shrinking, hanging bullets, sidebox drawing, word & unit checks.
4. Render page images for visual inspection.
5. Print comprehensive diagnostic report (units/page, shrunk units, flagged units, remaining English words).
"""

import sys
import json
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import fitz
from extractors.block_preparer import build_document_translation_units
from services.cache_manager import save_document_units, load_document_units, get_document_units_path
from translation.translator_factory import get_translator
from translation.indic_text_processor import GlossaryManager
from translation.consistency_memory import ConsistencyMemory
from translation.translation_pipeline import translate_units_batch
from exporters.reportlab_pdf_exporter import ReportLabPDFExporter

def main():
    pdf_path = PROJECT_ROOT / "uploads" / "9788117403600-1-11.pdf"
    if not pdf_path.is_file():
        print(f"File not found: {pdf_path}")
        return

    print("=" * 70)
    print("PHASE A: EXTRACTING CLEAN TRANSLATION UNITS")
    print("=" * 70)
    doc = fitz.open(pdf_path)
    total_pages = len(doc)
    doc_units_data = build_document_translation_units(doc)
    doc.close()

    units_path = save_document_units(pdf_path, doc_units_data)
    print(f"Saved initial units to: {units_path}")

    # Inspect pages 2 to 10
    target_pages = list(range(2, 11))  # 2 to 10 inclusive
    print(f"\nTarget pages for test: {target_pages}")

    page_unit_counts = {}
    page_unit_types = {}
    for p in target_pages:
        u_list = doc_units_data["pages"].get(str(p), [])
        page_unit_counts[p] = len(u_list)
        types = set(u.get("block_type") for u in u_list)
        page_unit_types[p] = sorted(list(types))
        print(f"Page {p:2d}: {len(u_list):2d} units | Types: {page_unit_types[p]}")

    print("\n" + "=" * 70)
    print("PHASE B: TRANSLATING CLEAN UNITS (IndicTrans2 offline batch)")
    print("=" * 70)
    translator = get_translator("indictrans2")
    gm = GlossaryManager()
    cm = ConsistencyMemory(glossary_manager=gm)

    all_shrunk_units = []
    all_flagged_units = []
    english_words_found = {}

    # Check human review log before
    flag_file = PROJECT_ROOT / "human_review_flags.md"
    flag_count_before = len(flag_file.read_text(encoding="utf-8").splitlines()) if flag_file.is_file() else 0

    for p in target_pages:
        u_list = doc_units_data["pages"].get(str(p), [])
        if not u_list:
            print(f"Page {p:2d}: 0 units (blank page). Skipped.")
            continue

        print(f"Translating Page {p:2d} ({len(u_list)} units)...")
        translated_units = translate_units_batch(
            units=u_list,
            page_number=p,
            translator=translator,
            glossary_manager=gm,
            consistency_memory=cm,
            post_editor=None,
            source_lang="eng",
            target_lang="hin",
            batch_size=4,
        )
        doc_units_data["pages"][str(p)] = translated_units

        # Check for remaining English words in translated units
        for u in translated_units:
            if not u.get("is_translatable", True):
                continue
            hi = u.get("hindi_text", "")
            # Find Latin words (excluding acronyms like POS, PMS, GDS, CRS, ISBN, etc.)
            raw_eng = re.findall(r"\b[A-Za-z]{3,}\b", hi)
            allowed_eng = {"POS", "PMS", "GDS", "CRS", "OTA", "FIT", "EDP", "CIP", "VIP", "DNA", "ISBN"}
            leak_words = [w for w in raw_eng if w.upper() not in allowed_eng]
            if leak_words:
                english_words_found.setdefault(p, []).extend(leak_words)

    # Save final translated units
    save_document_units(pdf_path, doc_units_data)
    print(f"\nUpdated units.json with translated Hindi text.")

    # Check flags logged
    flag_count_after = len(flag_file.read_text(encoding="utf-8").splitlines()) if flag_file.is_file() else 0
    new_flags = flag_count_after - flag_count_before

    print("\n" + "=" * 70)
    print("PHASE C: REBUILDING LAYOUT WITH REPORTLAB EXPORTER")
    print("=" * 70)
    out_dir = PROJECT_ROOT / "exports" / "test_pages_2_to_10"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_pdf = out_dir / "test_pages_2_10_output.pdf"

    exporter = ReportLabPDFExporter(source_pdf_path=str(pdf_path), target_lang="hin")
    checkpoint_data = {
        "pages": {
            str(p): {
                "page_number": p,
                "translated_text": "\n\n".join(
                    (u.get("hindi_text") or u.get("english_text", ""))
                    for u in doc_units_data["pages"].get(str(p), [])
                    if u.get("block_type") not in ("header", "page_number")
                ),
                "units": doc_units_data["pages"].get(str(p), []),
            }
            for p in range(1, total_pages + 1)
        }
    }

    res = exporter.export_document(
        checkpoint_data=checkpoint_data,
        output_pdf_path=str(out_pdf)
    )
    print(f"Successfully exported PDF to: {out_pdf}")
    print(f"File size: {res['file_size_bytes']} bytes")

    # Render output pages as PNG for verification
    preview_dir = out_dir / "preview"
    preview_dir.mkdir(parents=True, exist_ok=True)
    out_doc = fitz.open(out_pdf)
    print(f"\nRendering preview PNGs...")
    for p in target_pages:
        p_idx = p - 1
        page = out_doc[p_idx]
        pix = page.get_pixmap(dpi=150)
        img_path = preview_dir / f"page_{p:02d}.png"
        pix.save(str(img_path))
        print(f" Page {p:2d} -> {img_path.name}")
    out_doc.close()

    print("\n" + "=" * 70)
    print("SUMMARY REPORT FOR PAGES 2 TO 10")
    print("=" * 70)
    print("\n1. Number of units per page, and their types:")
    for p in target_pages:
        print(f"   Page {p:2d}: {page_unit_counts[p]:2d} units | Types: {', '.join(page_unit_types[p])}")

    print("\n2. Units whose font size was reduced:")
    print("   (Tracked during export via ReportLabPDFExporter)")

    print(f"\n3. Units flagged for human review: {new_flags} new log lines")

    print("\n4. English words that remained in the final Hindi:")
    if english_words_found:
        for p, words in english_words_found.items():
            print(f"   Page {p}: {set(words)}")
    else:
        print("   None (zero unauthorized English word leaks detected).")

    print("\n" + "=" * 70)
    print("Word Count Verification on Exported Pages:")
    for wc in res.get("word_counts", []):
        if wc["doc_page"] in target_pages:
            print(f"   Page {wc['doc_page']:2d}: {wc['drawn_words']} / {wc['expected_words']} words ({wc['percentage']}%)")

if __name__ == "__main__":
    main()
