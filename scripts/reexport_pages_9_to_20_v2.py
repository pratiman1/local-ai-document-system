"""
scripts/reexport_pages_9_to_20_v2.py
------------------------------------
Executes Step 6 plus pipeline wiring for PDF pages 9 to 20 of 9788117403600.pdf:
1. Extracts blocks via BlockPreparer.
2. Translates blocks via translation pipeline (IndicTrans2 + Glossary + hindi_rules + post_editor + quality_checker).
3. Reconstructs PDF with HarfBuzz Devanagari shaping & column-isolated layout to:
   exports/9788117403600-9-20_hindi_translated_book_v2.pdf
4. Renders PNGs at 150 dpi for English original and Hindi translation.
5. Audits for overflow, untranslated text, forbidden terms, and flags.
"""

import os
import sys
import time
import json
import shutil
import fitz
from pathlib import Path
from typing import Dict, Any, List

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from extractors.block_preparer import BlockPreparer
from translation.translator_factory import get_translator
from translation.translation_pipeline import translate_page
from translation.indic_text_processor import GlossaryManager
from translation.consistency_memory import ConsistencyMemory
from translation.hindi_rules import apply_pre_editor_hindi_rules
from translation.quality_checker import check_hindi_quality, log_human_review_flag
from services.post_editor import HindiPostEditor
from services.ai_provider import LocalServerProvider
from exporters.pdf_reconstructor import PDFReconstructor


def main():
    print("=" * 80)
    print("STARTING RE-EXPORT FOR PAGES 9 TO 20 (v2)")
    print("Document: uploads/9788117403600.pdf (PDF pages 9-20, Book Front Matter & Chapter 1)")
    print("Pipeline: block_preparer -> translation pipeline -> hindi_rules -> post_editor -> quality_checker -> PDFReconstructor")
    print("=" * 80)

    start_total_time = time.time()
    source_pdf = ROOT_DIR / "uploads" / "9788117403600.pdf"
    output_pdf = ROOT_DIR / "exports" / "9788117403600-9-20_hindi_translated_book_v2.pdf"
    debug_render_dir = ROOT_DIR / "debug" / "rendered_pages_v2"
    debug_render_dir.mkdir(parents=True, exist_ok=True)

    if not source_pdf.is_file():
        print(f"Error: Source PDF not found at {source_pdf}")
        sys.exit(1)

    doc = fitz.open(str(source_pdf))
    preparer = BlockPreparer(doc)

    # Initialize translation pipeline components
    print("\nInitializing translation components...")
    translator = get_translator("indictrans2")
    gm = GlossaryManager()
    cm = ConsistencyMemory(glossary_manager=gm)
    provider = LocalServerProvider(base_url="http://localhost:11434/v1", model_name="qwen2.5:3b-instruct")
    post_editor = HindiPostEditor(provider=provider, glossary_manager=gm, enabled=True)
    print("Translation components initialized.")

    target_pages = list(range(9, 21)) # Pages 9 to 20
    translated_pages_dict = {}
    page_timings = {}
    total_blocks_count = 0
    total_flagged_count = 0

    print(f"\nProcessing {len(target_pages)} pages: {target_pages}...")
    for p_num in target_pages:
        t_page_start = time.time()
        page = doc[p_num - 1]
        blocks = preparer.prepare_page(page, page_number=p_num)
        raw_blocks_dict = [b.to_dict() for b in blocks]
        total_blocks_count += len(raw_blocks_dict)

        translatable_count = sum(1 for b in raw_blocks_dict if b.get("is_translatable", True))
        print(f"\n--- PDF Page {p_num:02d} ({len(raw_blocks_dict)} blocks, {translatable_count} translatable) ---")

        page_data = {
            "page_number": p_num,
            "text": " ".join(b.get("text", "") for b in raw_blocks_dict if b.get("is_translatable", True)),
            "blocks": raw_blocks_dict,
        }

        page_res = translate_page(
            page_data=page_data,
            source_lang="eng",
            target_lang="hin",
            translator=translator,
            glossary_manager=gm,
            consistency_memory=cm,
            post_editor=post_editor,
        )

        t_elapsed = time.time() - t_page_start
        page_timings[p_num] = round(t_elapsed, 2)
        print(f"  Page {p_num:02d} translated in {t_elapsed:.1f}s")

        # Audit translated blocks
        q_rep = page_res.get("quality_report")
        if q_rep and not q_rep.is_valid:
            total_flagged_count += len(q_rep.issues)
            print(f"  ⚠️ Flagged issues on Page {p_num}: {len(q_rep.issues)}")

        translated_pages_dict[str(p_num)] = {
            "page_number": p_num,
            "translated_text": page_res.get("translated_text", ""),
            "cleaned_text": page_res.get("cleaned_text", ""),
            "blocks": page_res.get("translated_blocks", []),
            "quality_report": q_rep,
        }

    doc.close()

    # Save translation checkpoint
    ckpt_file = ROOT_DIR / "exports" / "9788117403600_9_20_v2_checkpoint.json"
    ckpt_payload = {
        "pages": {
            str(k): {
                "page_number": int(k),
                "translated_text": v["translated_text"],
                "cleaned_text": v["cleaned_text"],
                "blocks": v["blocks"],
            }
            for k, v in translated_pages_dict.items()
        }
    }
    with open(ckpt_file, "w", encoding="utf-8") as f:
        json.dump(ckpt_payload, f, ensure_ascii=False, indent=2, default=str)
    print(f"\nSaved translation checkpoint to {ckpt_file}")

    # Reconstruct PDF
    print("\n" + "=" * 80)
    print("RECONSTRUCTING BOOK PDF WITH HARFBUZZ SHAPING & COLUMN LAYOUT...")
    print("=" * 80)
    t_recon_start = time.time()

    reconstructor = PDFReconstructor(str(source_pdf), target_lang="hin")
    recon_summary = reconstructor.reconstruct_document(
        checkpoint_data=ckpt_payload,
        output_pdf_path=str(output_pdf),
        page_range=target_pages,
    )
    t_recon = time.time() - t_recon_start
    print(f"PDF reconstruction completed in {t_recon:.1f}s -> {output_pdf}")

    # Render pages to PNG at 150 DPI for visual inspection
    print("\nRendering English source and Hindi translation pages to PNG at 150 DPI...")
    src_doc = fitz.open(str(source_pdf))
    out_doc = fitz.open(str(output_pdf))

    artifacts_dir = Path("/Users/apple/.gemini/antigravity/brain/74bd16c1-dbb7-4bc7-9e6e-a2a96d646742/preview_v2")
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    rendered_pages_meta = []
    overflow_pages = []
    untranslated_pages = []

    for idx, real_p_num in enumerate(target_pages):
        export_p_idx = idx # 0-indexed in output_pdf (1 to 12)
        exp_p_num = idx + 1

        # Render English original
        src_page = src_doc[real_p_num - 1]
        pix_src = src_page.get_pixmap(dpi=150)
        src_png_name = f"page_{exp_p_num:02d}_english_p{real_p_num}.png"
        src_png_path = debug_render_dir / src_png_name
        pix_src.save(str(src_png_path))
        shutil.copy(str(src_png_path), str(artifacts_dir / src_png_name))

        # Render Hindi translation
        out_page = out_doc[export_p_idx]
        pix_out = out_page.get_pixmap(dpi=150)
        out_png_name = f"page_{exp_p_num:02d}_hindi_v2_p{real_p_num}.png"
        out_png_path = debug_render_dir / out_png_name
        pix_out.save(str(out_png_path))
        shutil.copy(str(out_png_path), str(artifacts_dir / out_png_name))

        # Audit page text from output PDF
        out_txt = out_page.get_text()
        p_rep = recon_summary.get("page_reports", {}).get(real_p_num, {})
        has_ovf = p_rep.get("overflow", False)
        if has_ovf:
            overflow_pages.append(exp_p_num)

        # Check for untranslated text
        # If output text contains large English blocks
        lines_en = [l for l in out_txt.splitlines() if len(l.split()) >= 4 and all(ord(c) < 128 for c in l if c.isalpha())]
        # Ignore allowed English words / headers
        filtered_lines_en = [l for l in lines_en if not any(w in l.lower() for w in ("unitext", "front office", "management-i", "isbn"))]
        if filtered_lines_en:
            untranslated_pages.append((exp_p_num, filtered_lines_en))

        rendered_pages_meta.append({
            "export_page": exp_p_num,
            "source_pdf_page": real_p_num,
            "english_png": str(artifacts_dir / src_png_name),
            "hindi_png": str(artifacts_dir / out_png_name),
            "overflow": has_ovf,
            "timing_sec": page_timings.get(real_p_num, 0.0),
        })

    src_doc.close()
    out_doc.close()

    total_run_time = time.time() - start_total_time

    # Print summary
    print("\n" + "=" * 80)
    print("RE-EXPORT EXECUTION SUMMARY (PAGES 9 TO 20)")
    print("=" * 80)
    print(f"Exported PDF:             {output_pdf}")
    print(f"Total Pages Exported:     {len(target_pages)}")
    print(f"Total Blocks Processed:   {total_blocks_count}")
    print(f"Blocks Flagged:           {total_flagged_count}")
    print(f"Pages with Overflow:      {overflow_pages if overflow_pages else 'None (0)'}")
    print(f"Pages with Untranslated:  {len(untranslated_pages)} ({[p[0] for p in untranslated_pages]})")
    print(f"Reconstruction Time:      {t_recon:.1f}s")
    print(f"Total Pipeline Run Time:  {total_run_time:.1f}s ({total_run_time/60:.2f} mins)")
    print("=" * 80)


if __name__ == "__main__":
    main()
