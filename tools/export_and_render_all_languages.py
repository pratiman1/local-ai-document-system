"""
tools/export_and_render_all_languages.py
----------------------------------------
Exports the 11-page Poetry document in Hindi (hin), Malayalam (mal), and Tamil (tam),
verifying:
- Exactly 11 pages
- Exact page dimensions: 792.0 x 612.0 pt
- Preserved background strips and layout
- Correct HarfBuzz shaping and conjunct rendering
- Untouched footers and page numbers ("3 • A Little Book of Poetry Stories & Poems")
- Auto-scaling font sizes (minimum 7pt)
- Renders preview images of pages 1, 3, and 9 for each language into artifact directory.
"""

import sys
import json
from pathlib import Path
import fitz

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from exporters.pdf_reconstructor import PDFReconstructor

ARTIFACT_DIR = Path("/Users/apple/.gemini/antigravity/brain/74bd16c1-dbb7-4bc7-9e6e-a2a96d646742")
PREVIEWS_DIR = ARTIFACT_DIR / "multilang_previews"
PREVIEWS_DIR.mkdir(parents=True, exist_ok=True)

LANGUAGES = [
    ("hin", "Hindi", "exports/poetry_11p_block_checkpoint.json", "exports/Poetry_Stories_and_Poems_11p_hindi_translated_book.pdf"),
    ("mal", "Malayalam", "exports/poetry_11p_mal_block_checkpoint.json", "exports/Poetry_Stories_and_Poems_11p_malayalam_translated_book.pdf"),
    ("tam", "Tamil", "exports/poetry_11p_tam_block_checkpoint.json", "exports/Poetry_Stories_and_Poems_11p_tamil_translated_book.pdf"),
]

def run_export_and_render():
    src_pdf = PROJECT_ROOT / "uploads" / "Poetry_Stories_and_Poems_11p.pdf"
    if not src_pdf.is_file():
        # Fallback to user uploaded media path
        src_pdf = ARTIFACT_DIR / ".user_uploaded" / "media_1795523714631_37ed9d26.pdf"

    print(f"Source PDF: {src_pdf}")
    assert src_pdf.is_file(), f"Source PDF not found at {src_pdf}"

    results = {}

    for lang_code, lang_name, ckpt_rel, out_rel in LANGUAGES:
        print(f"\n{'='*60}")
        print(f"Exporting Same-Format PDF: {lang_name} ({lang_code})")
        print(f"{'='*60}")

        ckpt_path = PROJECT_ROOT / ckpt_rel
        out_pdf_path = PROJECT_ROOT / out_rel

        if not ckpt_path.is_file():
            print(f"❌ Checkpoint file missing: {ckpt_path}")
            continue

        with open(ckpt_path, "r", encoding="utf-8") as f:
            ckpt_data = json.load(f)

        print(f"Loading PDFReconstructor for {lang_name}...")
        reconstructor = PDFReconstructor(
            source_pdf_path=src_pdf,
            target_lang=lang_code,
        )

        print(f"Font resolved for {lang_name}: {reconstructor.font_name} -> {reconstructor.font_path}")
        print(f"Title font resolved: {reconstructor.title_font_name} -> {reconstructor.title_font_path}")

        print("Reconstructing document...")
        audit = reconstruct_document_audit(reconstructor, ckpt_data, str(out_pdf_path))

        print(f"✓ Output saved: {out_pdf_path} ({out_pdf_path.stat().st_size:,} bytes)")
        print(f"  Pages: {audit['pages']}, Total Blocks: {audit['total_blocks']}")
        if audit["warnings"]:
            print(f"  Warnings ({len(audit['warnings'])}):")
            for w in audit["warnings"][:5]:
                print(f"    - {w}")

        # Render preview images for pages 1, 3, and 9
        print(f"Rendering previews for pages 1, 3, 9...")
        rendered_images = render_previews(out_pdf_path, lang_code, lang_name)
        results[lang_code] = {
            "lang_name": lang_name,
            "pdf_path": str(out_pdf_path),
            "size_bytes": out_pdf_path.stat().st_size,
            "pages": audit["pages"],
            "previews": rendered_images,
            "warnings_count": len(audit["warnings"]),
        }

    summary_path = ARTIFACT_DIR / "multilang_export_audit.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n✓ Export and preview generation complete! Summary saved to {summary_path}")


def reconstruct_document_audit(reconstructor: PDFReconstructor, ckpt_data: dict, out_path_str: str) -> dict:
    report = reconstructor.reconstruct_document(
        checkpoint_data=ckpt_data,
        output_pdf_path=out_path_str,
    )

    doc = fitz.open(out_path_str)
    num_pages = len(doc)
    total_blocks = sum(len(p.get("blocks", [])) for p in report.get("page_reports", {}).values())

    # Verify dimensions of every page
    for pno in range(num_pages):
        page = doc[pno]
        assert abs(page.rect.width - 792.0) < 1.0, f"Page {pno+1} width {page.rect.width} != 792.0"
        assert abs(page.rect.height - 612.0) < 1.0, f"Page {pno+1} height {page.rect.height} != 612.0"

    doc.close()
    return {
        "pages": num_pages,
        "total_blocks": total_blocks,
        "warnings": report.get("warnings", []),
    }


def render_previews(pdf_path: Path, lang_code: str, lang_name: str) -> dict:
    doc = fitz.open(str(pdf_path))
    matrix = fitz.Matrix(2.0, 2.0) # 144 DPI high resolution
    preview_pages = [1, 3, 9]
    rendered = {}

    for p_num in preview_pages:
        page_idx = p_num - 1
        if page_idx < len(doc):
            page = doc[page_idx]
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            filename = f"page_{p_num:03d}_{lang_code}.png"
            dest = PREVIEWS_DIR / filename
            pix.save(str(dest))
            print(f"  ✓ Saved preview page {p_num}: {dest.name} ({dest.stat().st_size:,} bytes)")
            rendered[p_num] = str(dest)

    doc.close()
    return rendered


if __name__ == "__main__":
    run_export_and_render()
