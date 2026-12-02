"""
scripts/run_part_e_pages_1_to_41.py
-----------------------------------
Runs Step 5 Part E: Full batch translation, post-editing, quality auditing,
and text assembly across PDF Pages 1 to 41.

Key Requirements:
1. Translates PDF pages 1 to 41 using typed blocks from debug/05_blocks_v2.json.
2. 20-Page Batch Plan with Recovery Checkpoints:
   - Batch 1: Pages 1 to 20 (checkpoint saved).
   - Batch 2: Pages 21 to 40 (checkpoint saved).
   - Batch 3: Page 41 (final completion).
3. 100% Offline: IndicTrans2 + Local Ollama (qwen2.5:3b-instruct).
4. Generates:
   - debug/06_hindi_v2.txt (Structured translated text with page & block markers).
   - debug/07_quality_report_v2.md (Comprehensive quality and audit report).
5. Reports forbidden terms remaining, blocks flagged, and total run time.
"""

import os
import sys
import time
import json
import dataclasses
import resource
import subprocess
from pathlib import Path
from typing import Dict, Any, List

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from translation.translator_factory import get_translator
from translation.translation_pipeline import translate_page
from translation.indic_text_processor import GlossaryManager
from translation.consistency_memory import ConsistencyMemory
from translation.quality_checker import check_hindi_quality, log_human_review_flag, HindiQualityReport
from services.post_editor import HindiPostEditor
from services.ai_provider import LocalServerProvider


def safe_json_default(obj):
    if dataclasses.is_dataclass(obj):
        return dataclasses.asdict(obj)
    if hasattr(obj, "__dict__"):
        return obj.__dict__
    return str(obj)


def get_memory_info():
    rusage = resource.getrusage(resource.RUSAGE_SELF)
    max_rss_mb = rusage.ru_maxrss / (1024 * 1024) if sys.platform == "darwin" else rusage.ru_maxrss / 1024
    try:
        swap_out = subprocess.check_output(["sysctl", "vm.swapusage"], text=True).strip()
    except Exception:
        swap_out = "N/A"
    return {"max_rss_mb": round(max_rss_mb, 2), "swap": swap_out}


def main():
    print("=" * 80)
    print("STARTING PART E: TRANSLATION & QUALITY AUDIT FOR PDF PAGES 1 TO 41")
    print("Offline Models: IndicTrans2 (MPS/Torch) + Ollama qwen2.5:3b-instruct")
    print("=" * 80)

    start_total_time = time.time()
    initial_mem = get_memory_info()
    print(f"Initial Memory: {initial_mem}")

    blocks_path = ROOT_DIR / "debug" / "05_blocks_v2.json"
    if not blocks_path.exists():
        print(f"Error: {blocks_path} not found!")
        sys.exit(1)

    with open(blocks_path, "r", encoding="utf-8") as f:
        all_blocks_data = json.load(f)

    # Initialize translation components
    print("\nInitializing pipeline components...")
    t_init = time.time()
    translator = get_translator("indictrans2")
    gm = GlossaryManager()
    cm = ConsistencyMemory(glossary_manager=gm)
    provider = LocalServerProvider(base_url="http://localhost:11434/v1", model_name="qwen2.5:3b-instruct")
    post_editor = HindiPostEditor(provider=provider, glossary_manager=gm, enabled=True)
    print(f"Components initialized in {time.time() - t_init:.2f}s")

    checkpoints_dir = ROOT_DIR / "exports" / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    # Check for existing checkpoint to resume cleanly if available
    translated_pages: Dict[int, Dict[str, Any]] = {}
    last_checkpoint_page = 0
    cp_40 = checkpoints_dir / "part_e_checkpoint_page_40.json"
    cp_20 = checkpoints_dir / "part_e_checkpoint_page_20.json"

    if cp_40.exists():
        print(f"Found checkpoint for page 40 at {cp_40}. Resuming from page 41...")
        with open(cp_40, "r", encoding="utf-8") as f:
            saved_data = json.load(f)
            for p_k, p_v in saved_data.get("pages", {}).items():
                translated_pages[int(p_k)] = p_v
            last_checkpoint_page = 40
    elif cp_20.exists():
        print(f"Found checkpoint for page 20 at {cp_20}. Resuming from page 21...")
        with open(cp_20, "r", encoding="utf-8") as f:
            saved_data = json.load(f)
            for p_k, p_v in saved_data.get("pages", {}).items():
                translated_pages[int(p_k)] = p_v
            last_checkpoint_page = 20

    pages_to_process = [p for p in range(1, 42) if p > last_checkpoint_page]
    print(f"Pages remaining to process: {pages_to_process}")

    # Process pages
    for p_num in pages_to_process:
        t_page_start = time.time()
        p_str = str(p_num)
        raw_blocks = all_blocks_data.get(p_str, [])

        if not raw_blocks:
            print(f"Page {p_num:02d}/41: [BLANK/NO BLOCKS] (0s)")
            translated_pages[p_num] = {
                "page_number": p_num,
                "text": "",
                "translated_text": "[Blank Page]",
                "translated_blocks": [],
                "page_time_sec": 0.0,
            }
            continue

        translatable_count = sum(1 for b in raw_blocks if b.get("is_translatable", True))
        page_data = {
            "page_number": p_num,
            "text": " ".join(b.get("text", "") for b in raw_blocks if b.get("is_translatable", True)),
            "blocks": raw_blocks,
        }

        print(f"Page {p_num:02d}/41: Translating {len(raw_blocks)} blocks ({translatable_count} translatable)...", end="", flush=True)

        page_res = translate_page(
            page_data=page_data,
            source_lang="eng",
            target_lang="hin",
            translator=translator,
            glossary_manager=gm,
            consistency_memory=cm,
            post_editor=post_editor,
        )
        t_page = time.time() - t_page_start
        page_res["page_time_sec"] = round(t_page, 2)
        translated_pages[p_num] = page_res
        print(f" Done in {t_page:.1f}s")

        # Save checkpoint every 20 pages
        if p_num in (20, 40, 41):
            cp_file = checkpoints_dir / f"part_e_checkpoint_page_{p_num}.json"
            cp_tmp = checkpoints_dir / f"part_e_checkpoint_page_{p_num}.tmp"
            cp_payload = {
                "checkpoint_page": p_num,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "elapsed_sec": round(time.time() - start_total_time, 2),
                "pages": {str(k): v for k, v in translated_pages.items()},
            }
            with open(cp_tmp, "w", encoding="utf-8") as f:
                json.dump(cp_payload, f, ensure_ascii=False, indent=2, default=safe_json_default)
            os.replace(cp_tmp, cp_file)
            print(f"  >>> Checkpoint saved: {cp_file} (Pages 1 to {p_num}) <<<")

    total_run_time = time.time() - start_total_time
    final_mem = get_memory_info()

    # --------------------------------------------------------------------------
    # QUALITY AUDIT & METRICS AGGREGATION
    # --------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("RUNNING COMPREHENSIVE QUALITY AUDIT ACROSS PAGES 1 TO 41...")
    print("=" * 80)

    total_blocks_count = 0
    total_translatable_blocks = 0
    total_flagged_blocks = 0
    forbidden_terms_tally: Dict[str, int] = {}
    formatting_errors_tally: Dict[str, int] = {}
    missing_nouns_tally: Dict[str, int] = {}
    entity_mismatches_tally: Dict[str, int] = {}
    page_audit_records: List[Dict[str, Any]] = []

    for p_num in range(1, 42):
        p_res = translated_pages.get(p_num, {})
        t_blocks = p_res.get("translated_blocks", [])
        page_flagged_count = 0
        page_issues = []

        for b in t_blocks:
            total_blocks_count += 1
            is_trans = b.get("is_translatable", True)
            if not is_trans:
                continue
            total_translatable_blocks += 1

            src = b.get("text", "")
            hi = b.get("translated_text", "")
            q_rep = check_hindi_quality(src, hi, page_number=p_num, auto_log_flags=True)

            if not q_rep.is_valid:
                total_flagged_blocks += 1
                page_flagged_count += 1
                for ft in q_rep.forbidden_terms_found:
                    forbidden_terms_tally[ft] = forbidden_terms_tally.get(ft, 0) + 1
                for fe in q_rep.formatting_errors_found:
                    formatting_errors_tally[fe] = formatting_errors_tally.get(fe, 0) + 1
                for mn in getattr(q_rep, "missing_nouns_found", []):
                    missing_nouns_tally[mn] = missing_nouns_tally.get(mn, 0) + 1
                for em in q_rep.entity_mismatches_found:
                    entity_mismatches_tally[em] = entity_mismatches_tally.get(em, 0) + 1
                for iss in q_rep.issues:
                    page_issues.append({
                        "block_id": b.get("block_id"),
                        "block_type": b.get("block_type"),
                        "category": iss.category,
                        "description": iss.description,
                        "snippet": iss.snippet,
                    })

        page_audit_records.append({
            "page_number": p_num,
            "total_blocks": len(t_blocks),
            "flagged_blocks": page_flagged_count,
            "page_time_sec": p_res.get("page_time_sec", 0.0),
            "issues": page_issues,
        })

    # --------------------------------------------------------------------------
    # WRITE EXPORT: debug/06_hindi_v2.txt
    # --------------------------------------------------------------------------
    out_txt_path = ROOT_DIR / "debug" / "06_hindi_v2.txt"
    with open(out_txt_path, "w", encoding="utf-8") as f:
        f.write("=" * 80 + "\n")
        f.write("LOCAL AI DOCUMENT SYSTEM - PART E HINDI TRANSLATION (v2)\n")
        f.write("Document: Unitext For IInd Year: Front Office Management-I\n")
        f.write("Language: English -> Hindi (hin_Deva)\n")
        f.write("Pages: 1 to 41\n")
        f.write(f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 80 + "\n\n")

        for p_num in range(1, 42):
            p_res = translated_pages.get(p_num, {})
            f.write(f"--- PDF PAGE {p_num:02d} ---\n")
            t_blocks = p_res.get("translated_blocks", [])
            if not t_blocks:
                f.write("[Blank Page / No Text]\n\n")
                continue

            for b in t_blocks:
                b_id = b.get("block_id", 0)
                b_type = b.get("block_type", "paragraph")
                hi_text = b.get("translated_text", "")
                is_bold = b.get("is_bold", False)
                font_sz = b.get("font_size", 0.0)

                f.write(f"[BLOCK {b_id} | {b_type} | bold={is_bold} | size={font_sz}]\n")
                f.write(f"{hi_text}\n\n")

            f.write("-" * 60 + "\n\n")

    print(f"Exported structured Hindi text to: {out_txt_path}")

    # --------------------------------------------------------------------------
    # WRITE QUALITY REPORT: debug/07_quality_report_v2.md
    # --------------------------------------------------------------------------
    out_md_path = ROOT_DIR / "debug" / "07_quality_report_v2.md"
    with open(out_md_path, "w", encoding="utf-8") as f:
        f.write("# Part E Translation & Quality Audit Report (Pages 1 to 41)\n\n")
        f.write(f"**Generated:** {time.strftime('%Y-%m-%d %H:%M:%S')}  \n")
        f.write(f"**Scope:** PDF Pages 1 to 41 (Book Front Matter, TOC, Preface, Chapter 1)  \n")
        f.write(f"**Models:** IndicTrans2 (100% Offline) + Ollama `qwen2.5:3b-instruct`  \n\n")

        f.write("## 1. Executive Summary\n\n")
        f.write("| Metric | Value |\n")
        f.write("|:---|:---|\n")
        f.write(f"| Total Pages Processed | 41 |\n")
        f.write(f"| Total Blocks Processed | {total_blocks_count} |\n")
        f.write(f"| Translatable Blocks | {total_translatable_blocks} |\n")
        f.write(f"| Blocks Flagged for Review | {total_flagged_blocks} ({(total_flagged_blocks/max(1, total_translatable_blocks))*100:.1f}%) |\n")
        f.write(f"| Forbidden Terms Remaining | {sum(forbidden_terms_tally.values())} |\n")
        f.write(f"| Formatting Anomalies | {sum(formatting_errors_tally.values())} |\n")
        f.write(f"| Missing Content Nouns | {sum(missing_nouns_tally.values())} |\n")
        f.write(f"| Total Pipeline Run Time | {total_run_time:.1f}s ({total_run_time/60:.2f} mins) |\n")
        f.write(f"| Average Time Per Page | {total_run_time/41:.2f}s |\n")
        f.write(f"| Peak RSS Memory | {final_mem['max_rss_mb']} MB |\n\n")

        f.write("## 2. Forbidden Terms Audit (Table B Check)\n\n")
        if forbidden_terms_tally:
            f.write("| Forbidden Term Detected | Frequency | Resolution / Rule Applied |\n")
            f.write("|:---|:---|:---|\n")
            for term, count in forbidden_terms_tally.items():
                f.write(f"| `{term}` | {count} | Flagged in `human_review_flags.md` |\n")
        else:
            f.write("✅ **Zero forbidden terms detected!** All Table B terms (सामने का कार्यालय, सामने की मेज, कब्जा, उपज, कबूतर, सत्र) were successfully neutralized by glossary and deterministic rules.\n")
        f.write("\n")

        f.write("## 3. Formatting & Entity Preservation Audit\n\n")
        f.write("| Category | Count | Status |\n")
        f.write("|:---|:---|:---|\n")
        f.write(f"| Spaced Section Numbers (e.g. `1. 1`) | {formatting_errors_tally.get('spaced_number', 0)} | Normalizer glued |\n")
        f.write(f"| Dot-Leader Runs | {formatting_errors_tally.get('stray_dot_leaders', 0)} | Preserved in TOC lines |\n")
        f.write(f"| Missing Content Nouns | {sum(missing_nouns_tally.values())} | Flagged for review |\n")
        f.write(f"| Entity / ISBN / URL Mismatches | {sum(entity_mismatches_tally.values())} | Preserved |\n\n")

        f.write("## 4. Per-Page Summary Table (Pages 1 to 41)\n\n")
        f.write("| Page | Blocks | Flagged | Page Time | Status Summary |\n")
        f.write("|:---|:---|:---|:---|:---|\n")
        for rec in page_audit_records:
            st = "Clean" if rec["flagged_blocks"] == 0 else f"{rec['flagged_blocks']} issue(s)"
            f.write(f"| Page {rec['page_number']:02d} | {rec['total_blocks']} | {rec['flagged_blocks']} | {rec['page_time_sec']}s | {st} |\n")
        f.write("\n")

        f.write("## 5. Detailed Flagged Issues for Human Review\n\n")
        flagged_count = 0
        for rec in page_audit_records:
            if rec["issues"]:
                f.write(f"### Page {rec['page_number']:02d}\n")
                for iss in rec["issues"]:
                    flagged_count += 1
                    f.write(f"- **[Block {iss['block_id']} ({iss['block_type']}) - {iss['category'].upper()}]:** {iss['description']}  \n")
                    f.write(f"  `Snippet:` {iss['snippet']}\n")
                f.write("\n")
        if flagged_count == 0:
            f.write("✅ No blocks flagged for manual review.\n")

    print(f"Exported quality report to: {out_md_path}")

    # --------------------------------------------------------------------------
    # CONSOLE SUMMARY
    # --------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("PART E COMPLETE EXECUTION SUMMARY")
    print("=" * 80)
    print(f"Total Pages Processed:     41")
    print(f"Total Blocks Processed:    {total_blocks_count}")
    print(f"Translatable Blocks:       {total_translatable_blocks}")
    print(f"Forbidden Terms Remaining: {sum(forbidden_terms_tally.values())}")
    print(f"Blocks Flagged for Review: {total_flagged_blocks}")
    print(f"Total Pipeline Run Time:   {total_run_time:.1f}s ({total_run_time/60:.2f} minutes)")
    print(f"Outputs Created:")
    print(f"  - {out_txt_path}")
    print(f"  - {out_md_path}")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
