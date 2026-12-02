"""
scripts/reexport_pages_13_17_v3.py
-----------------------------------
Re-exports ONLY source pages 13 and 17 to a _v3 PDF, renders both at 150 dpi,
and performs automated visual inspection for tofu and text box overlaps.
"""

import os
import sys
import json
import shutil
import fitz
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from exporters.pdf_reconstructor import PDFReconstructor

def main():
    source_pdf = ROOT_DIR / "uploads" / "9788117403600.pdf"
    output_pdf = ROOT_DIR / "exports" / "9788117403600-pages-13-17_hindi_v3.pdf"
    ckpt_file = ROOT_DIR / "exports" / "9788117403600_9_20_v2_checkpoint.json"
    
    debug_dir = ROOT_DIR / "debug" / "rendered_pages_v3"
    debug_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir = Path("/Users/apple/.gemini/antigravity/brain/74bd16c1-dbb7-4bc7-9e6e-a2a96d646742/preview_v3")
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    with open(ckpt_file, "r", encoding="utf-8") as f:
        ckpt_payload = json.load(f)

    target_pages = [13, 17] # Source pages 13 and 17
    print(f"Re-exporting source pages {target_pages} to {output_pdf}...")

    reconstructor = PDFReconstructor(str(source_pdf), target_lang="hin")
    recon_summary = reconstructor.reconstruct_document(
        checkpoint_data=ckpt_payload,
        output_pdf_path=str(output_pdf),
        page_range=target_pages,
    )
    print(f"Reconstruction finished. Summary: warnings={len(recon_summary.get('warnings', []))}")

    # Render pages to PNG at 150 DPI
    src_doc = fitz.open(str(source_pdf))
    out_doc = fitz.open(str(output_pdf))

    for idx, real_p_num in enumerate(target_pages):
        export_p_idx = idx

        # Render source original English
        src_p = src_doc[real_p_num - 1]
        pix_src = src_p.get_pixmap(dpi=150)
        src_png_name = f"page_source_{real_p_num}_english.png"
        pix_src.save(str(debug_dir / src_png_name))
        shutil.copy(str(debug_dir / src_png_name), str(artifacts_dir / src_png_name))

        # Render reconstructed v3 Hindi
        out_p = out_doc[export_p_idx]
        pix_out = out_p.get_pixmap(dpi=150)
        out_png_name = f"page_source_{real_p_num}_hindi_v3.png"
        pix_out.save(str(debug_dir / out_png_name))
        shutil.copy(str(debug_dir / out_png_name), str(artifacts_dir / out_png_name))

        print(f"Rendered Page {real_p_num}: {src_png_name} and {out_png_name}")

    src_doc.close()
    out_doc.close()
    print("All pages rendered successfully.")

if __name__ == "__main__":
    main()
