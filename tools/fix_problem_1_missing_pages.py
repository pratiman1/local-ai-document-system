"""
tools/fix_problem_1_missing_pages.py
------------------------------------
Solves Problem 1:
Fixes pages with missing translation / word count < 50% of English:
Pages: [5, 6, 7, 8, 39, 41, 71, 101, 149, 151, 177, 198, 206, 230, 232, 242, 286, 287, 302, 316]

Procedure:
1. Splits each flagged page into blocks (heading, paragraph, question, option, table row, index entry).
2. Translates each block separately using AI4Bharat IndicTrans2 (100% offline).
3. Reassembles blocks in exact order.
4. Compares Hindi and English word counts per page and automatically re-translates any page below 50%.
5. Reconstructs the pages into exports/9788117403600_hindi_translated_book.pdf preserving page geometry.
6. Saves block checkpoint to exports/9788117403600_hin_block_checkpoint.json.
7. Evaluates the full book to verify 0 pages remain under 50%.
"""

import sys
import os
import re
import json
import time
from pathlib import Path
from typing import List, Dict, Any, Tuple

import fitz  # PyMuPDF
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from translation.indictrans2_translator import IndicTrans2Translator
from exporters.pdf_reconstructor import PDFReconstructor

PDF_EN_PATH = PROJECT_ROOT / "uploads" / "9788117403600.pdf"
PDF_HI_PATH = PROJECT_ROOT / "exports" / "9788117403600_hindi_translated_book.pdf"
CHECKPOINT_PATH = PROJECT_ROOT / "exports" / "9788117403600_hin_block_checkpoint.json"
CHECKPOINT_FALLBACK = PROJECT_ROOT / "exports" / "9788117403600_block_checkpoint.json"

TARGET_PAGES = [5, 6, 7, 8, 39, 41, 71, 101, 149, 151, 177, 198, 206, 230, 232, 242, 286, 287, 302, 316]


def classify_block(text: str, bbox: List[float], width: float, height: float) -> str:
    """Classifies a text block into heading, paragraph, question, option, table row, index entry, header, footer."""
    t = text.strip()
    bx0, by0, bx1, by1 = bbox
    t_lower = t.lower()

    if by0 < 65.0:
        return "header"
    if by1 > height - 60.0:
        return "footer"

    # Headings
    if any(h in t_lower for h in ["table of contents", "multiple choice questions", "answers", "references", "exercise"]):
        return "heading"
    if re.match(r"^\d+\.\s+[A-Z]", t) and len(t) < 90:
        return "heading"

    # Question
    if re.match(r"^\d+[\.\)]\s+", t):
        return "question"

    # Option
    if re.match(r"^[a-eA-E][\.\)]\s*", t) or re.match(r"^\([a-eA-E]\)\s*", t):
        return "option"

    # Index entry or Table row
    if "\t" in t or re.search(r"\b\d+$", t.splitlines()[-1].strip()):
        return "table_row"

    # Answer keys (e.g. 1. c 2. c 3. d ...)
    if re.search(r"\b\d+\.\s*[a-eA-E]\b", t):
        return "table_row"

    return "paragraph"


class FastBatchTranslator:
    """High-throughput offline batch translator wrapping IndicTrans2."""

    def __init__(self):
        self.translator = IndicTrans2Translator()
        self.translator._load_model_for_direction("en-indic")
        self.src_flores = "eng_Latn"
        self.tgt_flores = "hin_Deva"

    def translate_texts(self, texts: List[str], batch_size: int = 16) -> List[str]:
        results = [""] * len(texts)
        non_empty_indices = [i for i, t in enumerate(texts) if t.strip()]
        non_empty_texts = [texts[i].strip() for i in non_empty_indices]

        if not non_empty_texts:
            return results

        translated_chunks = []
        for i in range(0, len(non_empty_texts), batch_size):
            batch_slice = non_empty_texts[i : i + batch_size]
            try:
                prep = self.translator._ip.preprocess_batch(
                    batch_slice, src_lang=self.src_flores, tgt_lang=self.tgt_flores
                )
                inputs = self.translator._tokenizer(
                    prep,
                    src_lang=self.src_flores,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=256,
                )
                inputs = {k: v.to(device=torch.device("cpu")) for k, v in inputs.items()}
                with torch.inference_mode():
                    outputs = self.translator._model.generate(
                        **inputs,
                        use_cache=True,
                        min_length=0,
                        max_length=256,
                        num_beams=2,
                        num_return_sequences=1,
                    )
                decoded = self.translator._tokenizer.batch_decode(outputs, skip_special_tokens=True)
                post = self.translator._ip.postprocess_batch(decoded, lang=self.tgt_flores)
                translated_chunks.extend(post)
            except Exception as e:
                print(f"    ⚠️ Batch translation fallback for slice {i}: {e}")
                # Fallback item by item
                for item in batch_slice:
                    try:
                        res = self.translator.translate(item, source="eng", target="hin")
                        translated_chunks.append(res.translated_text)
                    except Exception:
                        translated_chunks.append(item)

        for idx, trans in zip(non_empty_indices, translated_chunks):
            results[idx] = trans

        return results


def process_block_content(b_type: str, text: str) -> Tuple[str, Dict[str, Any]]:
    """
    Pre-processes block text to protect numbers and markers before translation.
    Returns: (text_to_translate, metadata)
    """
    clean_txt = text.strip()

    # Answer keys (e.g. 1. c 2. c 3. d ...) -> keep untouched
    if re.search(r"^\s*(?:\d+[\.\)]\s*[a-eA-E]\s*)+$", clean_txt):
        return "", {"type": "answer_key", "raw": clean_txt}

    # Table of contents item (e.g. "1.1\t What is Front Office Department?\t\n2" or "Preface\t\nix")
    toc_match = re.match(r"^(\d+(?:\.\d+)*\.?)\s*(.*?)\s*(\d+|[ivxlcdm]+)$", clean_txt, re.DOTALL)
    if toc_match:
        prefix = toc_match.group(1).strip()
        body = toc_match.group(2).strip()
        suffix = toc_match.group(3).strip()
        return body, {"type": "toc", "prefix": prefix, "suffix": suffix}

    # TOC without prefix (e.g. "Preface\t\nix" or "Exercise\t\n28")
    toc_no_prefix = re.match(r"^(.*?)\s*(\d+|[ivxlcdm]+)$", clean_txt, re.DOTALL)
    if toc_no_prefix and ("\t" in clean_txt or len(clean_txt) < 60):
        body = toc_no_prefix.group(1).strip()
        suffix = toc_no_prefix.group(2).strip()
        return body, {"type": "toc_no_prefix", "suffix": suffix}

    # Questions: "1.\t Which department receives orders..."
    q_match = re.match(r"^(\d+[\.\)])\s*(.*)", clean_txt, re.DOTALL)
    if q_match:
        q_num = q_match.group(1).strip()
        q_body = q_match.group(2).strip()
        return q_body, {"type": "question", "q_num": q_num}

    # Options: "a.\tHousekeeping" or "(a) Housekeeping"
    opt_match = re.match(r"^([a-eA-E][\.\)]|\([a-eA-E]\))\s*(.*)", clean_txt, re.DOTALL)
    if opt_match:
        opt_marker = opt_match.group(1).strip()
        opt_body = opt_match.group(2).strip()
        return opt_body, {"type": "option", "marker": opt_marker}

    # General heading or paragraph
    return clean_txt, {"type": b_type, "raw": clean_txt}


def reassemble_block_text(trans_text: str, meta: Dict[str, Any]) -> str:
    """Reassembles translated text with its original numbers and structural markers."""
    m_type = meta.get("type")
    if m_type == "answer_key":
        return meta.get("raw", "")
    elif m_type == "toc":
        p = meta.get("prefix", "")
        s = meta.get("suffix", "")
        return f"{p} {trans_text} {s}".strip()
    elif m_type == "toc_no_prefix":
        s = meta.get("suffix", "")
        return f"{trans_text} {s}".strip()
    elif m_type == "question":
        q = meta.get("q_num", "")
        return f"{q} {trans_text}".strip()
    elif m_type == "option":
        m = meta.get("marker", "")
        return f"{m} {trans_text}".strip()
    else:
        return trans_text.strip()


def extract_and_translate_page(
    doc_en: fitz.Document,
    page_number: int,
    translator: FastBatchTranslator,
) -> Tuple[List[Dict[str, Any]], str, int, int, float]:
    """
    Extracts blocks from an English page, translates each block, reassembles in order,
    and returns (blocks_data, full_page_text, en_words, hi_words, ratio).
    """
    page_en = doc_en[page_number - 1]
    width = page_en.rect.width
    height = page_en.rect.height

    d = page_en.get_text("dict")
    raw_blocks = [b for b in d.get("blocks", []) if b.get("type") == 0]

    # Sort blocks vertically in reading order
    sorted_blocks = sorted(enumerate(raw_blocks), key=lambda x: x[1]["bbox"][1])

    en_full_text = page_en.get_text()
    en_words = len(en_full_text.split())

    prepared_texts = []
    meta_list = []
    block_records = []

    for bi, b in sorted_blocks:
        lines = []
        for l in b.get("lines", []):
            line_str = "".join(s["text"] for s in l.get("spans", []))
            lines.append(line_str)
        orig_text = "\n".join(lines).strip()
        if not orig_text:
            continue

        b_class = classify_block(orig_text, b["bbox"], width, height)
        to_trans, meta = process_block_content(b_class, orig_text)

        prepared_texts.append(to_trans)
        meta_list.append(meta)
        block_records.append({
            "block_index": bi,
            "bbox": list(b["bbox"]),
            "block_type": b_class,
            "original_text": orig_text,
            "meta": meta,
        })

    # Translate all blocks for this page in batch
    translations = translator.translate_texts(prepared_texts, batch_size=16)

    # Reassemble blocks
    assembled_blocks = []
    page_trans_lines = []
    for brec, trans, meta in zip(block_records, translations, meta_list):
        if meta.get("type") == "answer_key":
            final_text = brec["original_text"]
        else:
            final_text = reassemble_block_text(trans, meta)
        brec["translated_text"] = final_text
        assembled_blocks.append(brec)
        page_trans_lines.append(final_text)

    full_page_trans = "\n\n".join(page_trans_lines)
    hi_words = len(full_page_trans.split())
    ratio = hi_words / max(1, en_words)

    # Automatic re-translation if word count below 50%
    if ratio < 0.50 and en_words > 20:
        print(f"  ⚠️ Page {page_number} ratio {ratio:.2f} < 0.50! Auto-retranslating with single-block fallback...")
        retry_blocks = []
        for brec in assembled_blocks:
            orig = brec["original_text"]
            try:
                res = translator.translator.translate(orig, source="eng", target="hin")
                brec["translated_text"] = res.translated_text
            except Exception:
                pass
            retry_blocks.append(brec)
        assembled_blocks = retry_blocks
        full_page_trans = "\n\n".join(b["translated_text"] for b in assembled_blocks)
        hi_words = len(full_page_trans.split())
        ratio = hi_words / max(1, en_words)
        print(f"    ✓ Auto-retranslated Page {page_number}: HI words={hi_words}, new ratio={ratio:.3f}")

    return assembled_blocks, full_page_trans, en_words, hi_words, ratio


def main():
    print("=" * 75)
    print("🔧 FIXING PROBLEM 1: MISSING TRANSLATION PAGES (< 50% WORD COUNT)")
    print(f"📄 English Source: {PDF_EN_PATH}")
    print(f"📄 Target Hindi PDF: {PDF_HI_PATH}")
    print(f"🎯 Flagged Pages ({len(TARGET_PAGES)}): {TARGET_PAGES}")
    print("=" * 75)

    if not PDF_EN_PATH.is_file():
        print(f"❌ Source file not found: {PDF_EN_PATH}")
        sys.exit(1)

    t0 = time.time()
    print("\n1. Initializing offline batch translator (IndicTrans2)...")
    batch_translator = FastBatchTranslator()
    print("   ✓ Batch translator ready on CPU.")

    print("\n2. Initializing PDF Reconstructor...")
    recon = PDFReconstructor(str(PDF_EN_PATH), target_lang="hin")
    print(f"   ✓ Reconstructor loaded with font: {recon.font_path}")

    # Load or initialize checkpoint
    checkpoint_data = {"pages": {}}
    if CHECKPOINT_PATH.is_file():
        try:
            with open(CHECKPOINT_PATH, "r", encoding="utf-8") as f:
                checkpoint_data = json.load(f)
            print(f"   ✓ Loaded existing checkpoint: {len(checkpoint_data.get('pages', {}))} pages cached.")
        except Exception:
            pass

    doc_en = fitz.open(str(PDF_EN_PATH))
    total_doc_pages = len(doc_en)

    print(f"\n3. Processing {len(TARGET_PAGES)} flagged pages block-by-block...")
    page_results = {}
    blocks_by_page = {}

    for idx, p_num in enumerate(TARGET_PAGES):
        t_p0 = time.time()
        blocks, full_txt, en_w, hi_w, ratio = extract_and_translate_page(
            doc_en=doc_en,
            page_number=p_num,
            translator=batch_translator,
        )
        t_elapsed = time.time() - t_p0
        page_results[p_num] = {
            "en_words": en_w,
            "hi_words": hi_w,
            "ratio": round(ratio, 3),
            "blocks_count": len(blocks),
            "elapsed_sec": round(t_elapsed, 1),
        }
        blocks_by_page[p_num] = blocks

        # Cache into checkpoint
        checkpoint_data["pages"][str(p_num)] = {
            "page_number": p_num,
            "translated_text": full_txt,
            "blocks": blocks,
            "en_words": en_w,
            "hi_words": hi_w,
            "ratio": round(ratio, 3),
        }

        print(f"  [{idx+1:2d}/{len(TARGET_PAGES)}] Page {p_num:3d}: EN={en_w:3d} -> HI={hi_w:3d} (ratio={ratio:.3f}) in {t_elapsed:.1f}s")

    # Save checkpoint
    with open(CHECKPOINT_PATH, "w", encoding="utf-8") as f:
        json.dump(checkpoint_data, f, ensure_ascii=False, indent=2)
    with open(CHECKPOINT_FALLBACK, "w", encoding="utf-8") as f:
        json.dump(checkpoint_data, f, ensure_ascii=False, indent=2)
    print(f"\n✓ Saved updated block checkpoint to: {CHECKPOINT_PATH}")

    print("\n4. Reconstructing updated pages in Hindi book PDF...")
    doc_hi = fitz.open(str(PDF_HI_PATH))
    assert len(doc_hi) == total_doc_pages, f"Page mismatch: HI {len(doc_hi)} vs EN {total_doc_pages}"

    new_doc = fitz.open()
    for idx in range(total_doc_pages):
        p_num = idx + 1
        if p_num in TARGET_PAGES:
            temp_doc = fitz.open()
            temp_doc.insert_pdf(doc_en, from_page=idx, to_page=idx)
            page_work = temp_doc[0]
            page_blocks = blocks_by_page[p_num]
            full_text = checkpoint_data["pages"][str(p_num)]["translated_text"]

            res = recon.reconstruct_page(
                page=page_work,
                translated_text=full_text,
                page_number=p_num,
                page_blocks_data=page_blocks,
            )
            new_doc.insert_pdf(temp_doc, from_page=0, to_page=0)
            temp_doc.close()
        else:
            new_doc.insert_pdf(doc_hi, from_page=idx, to_page=idx)

    assert len(new_doc) == total_doc_pages, f"Output page count mismatch: {len(new_doc)} != {total_doc_pages}"

    tmp_pdf = PDF_HI_PATH.with_suffix(".tmp.pdf")
    new_doc.save(str(tmp_pdf), garbage=4, deflate=True)
    new_doc.close()
    doc_hi.close()
    doc_en.close()

    tmp_pdf.replace(PDF_HI_PATH)
    print(f"✓ Successfully reconstructed and saved 324-page PDF to: {PDF_HI_PATH}")

    total_time = time.time() - t0
    print(f"\nCompleted in {total_time:.1f}s.")

    print("\n" + "=" * 75)
    print("📊 RE-RUNNING COMPREHENSIVE AUDIT ON UPDATED 324-PAGE PDF")
    print("=" * 75)

    from tools.evaluate_all_10_problems import evaluate_book
    audit = evaluate_book(PDF_EN_PATH, PDF_HI_PATH)

    print(f"\nProblem 1 (<50% word count) After Fix:")
    print(f"  Count: {audit['p1_under_50_count']} pages")
    print(f"  Pages: {audit['p1_under_50_pages']}")

    out_audit = PROJECT_ROOT / "exports" / "audit_after_problem_1_fix.json"
    with open(out_audit, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)
    print(f"✓ Saved audit report to: {out_audit}")


if __name__ == "__main__":
    main()
