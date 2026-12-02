"""
tools/generate_blocks_v2.py
---------------------------
Extracts typed blocks for pages 1 to 41 of uploads/9788117403600.pdf
and outputs debug/05_blocks_v2.json.
"""

import sys
import json
from pathlib import Path
import fitz

root = Path(__file__).resolve().parent.parent
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

from extractors.block_preparer import BlockPreparer, prepare_document_blocks

def main():
    root = Path(__file__).resolve().parent.parent
    pdf_path = root / "uploads" / "9788117403600.pdf"
    doc = fitz.open(pdf_path)

    full_blocks = prepare_document_blocks(doc)
    out_blocks = {p: full_blocks[p] for p in range(1, 42) if p in full_blocks}

    out_path = root / "debug" / "05_blocks_v2.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out_blocks, f, ensure_ascii=False, indent=2)

    print(f"Successfully generated {out_path} ({out_path.stat().st_size} bytes)")

    print("\n" + "=" * 60)
    print("PAGE 2 (PDF Page 12) TYPED BLOCKS:")
    print("=" * 60)
    for b in out_blocks[12]:
        order = b["order"]
        b_type = b["type"]
        sec = b.get("section_number", "")
        lbl = b.get("label", "")
        txt = b["text"]
        print(f"[{order}] {b_type.upper():<12} sec='{sec}' lbl='{lbl}' | text={txt[:80]}...")

    print("\n" + "=" * 60)
    print("PAGE 15 (PDF Page 25) TYPED BLOCKS:")
    print("=" * 60)
    for b in out_blocks[25]:
        order = b["order"]
        b_type = b["type"]
        sec = b.get("section_number", "")
        lbl = b.get("label", "")
        txt = b["text"]
        print(f"[{order}] {b_type.upper():<12} sec='{sec}' lbl='{lbl}' | text={txt[:80]}...")

if __name__ == "__main__":
    main()
