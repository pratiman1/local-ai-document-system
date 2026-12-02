"""
scripts/run_part_d_live.py
--------------------------
Runs Step 5 Part D Live Model Evaluation on PDF Page 25 and PDF Page 12.
Measures time per block, memory before and after, swap usage, and acceptance rate.
"""

import os
import sys
import time
import json
import resource
import subprocess
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from translation.translator_factory import get_translator
from translation.translation_pipeline import translate_page
from translation.indic_text_processor import GlossaryManager
from translation.consistency_memory import ConsistencyMemory
from services.post_editor import HindiPostEditor
from services.ai_provider import LocalServerProvider


def get_memory_info():
    rusage = resource.getrusage(resource.RUSAGE_SELF)
    max_rss_mb = rusage.ru_maxrss / (1024 * 1024) if sys.platform == "darwin" else rusage.ru_maxrss / 1024
    # Check swap
    try:
        swap_out = subprocess.check_output(["sysctl", "vm.swapusage"], text=True).strip()
    except Exception:
        swap_out = "N/A"
    return {"max_rss_mb": round(max_rss_mb, 2), "swap": swap_out}


def run_evaluation():
    print("=" * 70)
    print("STARTING PART D LIVE EVALUATION WITH qwen2.5:3b-instruct")
    print("=" * 70)

    mem_start = get_memory_info()
    print(f"Initial Memory: {mem_start}")

    blocks_path = ROOT_DIR / "debug" / "05_blocks_v2.json"
    with open(blocks_path, "r", encoding="utf-8") as f:
        all_blocks_data = json.load(f)

    # Initialize components
    t_init_start = time.time()
    translator = get_translator("indictrans2")
    gm = GlossaryManager()
    cm = ConsistencyMemory(glossary_manager=gm)
    provider = LocalServerProvider(base_url="http://localhost:11434/v1", model_name="qwen2.5:3b-instruct")
    post_editor = HindiPostEditor(provider=provider, glossary_manager=gm, enabled=True)
    t_init = time.time() - t_init_start
    print(f"Components initialized in {t_init:.2f}s")

    pages_to_test = [25, 12]
    all_results = {}
    total_real_blocks = 0
    total_accepted_blocks = 0
    total_improved_blocks = 0
    total_unchanged_blocks = 0
    total_rejected_blocks = 0
    block_times = []

    for p_num in pages_to_test:
        print(f"\n>>> PROCESSING PDF PAGE {p_num} <<<")
        p_str = str(p_num)
        raw_blocks = all_blocks_data.get(p_str, [])
        if not raw_blocks:
            print(f"Warning: No blocks found for page {p_num}")
            continue

        page_data = {
            "page_number": p_num,
            "text": " ".join(b.get("text", "") for b in raw_blocks if b.get("is_translatable", True)),
            "blocks": raw_blocks
        }

        t_page_start = time.time()
        # Reset audit log for page
        pre_audit_count = len(post_editor.audit_log)

        trans_res = translate_page(
            page_data=page_data,
            source_lang="eng",
            target_lang="hin",
            translator=translator,
            glossary_manager=gm,
            consistency_memory=cm,
            post_editor=post_editor,
        )
        t_page = time.time() - t_page_start

        page_audit = post_editor.audit_log[pre_audit_count:]
        page_blocks_res = trans_res.get("translated_blocks", [])

        page_data_report = []
        for idx, b in enumerate(page_blocks_res):
            b_id = b.get("block_id", idx + 1)
            b_type = b.get("block_type", "paragraph")
            is_trans = b.get("is_translatable", True)
            src_txt = b.get("text", "")
            final_txt = b.get("translated_text", "")

            # Find audit log entry
            audit_entry = next((a for a in page_audit if a.get("source") == src_txt or a.get("candidate") == final_txt), None)
            if not audit_entry and page_audit and is_trans:
                # Check if it was chunked
                audit_entry = next((a for a in page_audit if src_txt in a.get("source", "") or a.get("source", "") in src_txt), None)

            if is_trans:
                total_real_blocks += 1
                status = audit_entry.get("status", "unknown") if audit_entry else "not_audited"
                reason = audit_entry.get("reason", "unknown") if audit_entry else "not_audited"
                draft_txt = audit_entry.get("draft", final_txt) if audit_entry else final_txt
                cand_txt = audit_entry.get("candidate", final_txt) if audit_entry else final_txt
                
                is_changed = (final_txt.strip() != draft_txt.strip())
                if status == "accepted":
                    total_accepted_blocks += 1
                    if is_changed:
                        total_improved_blocks += 1
                    else:
                        total_unchanged_blocks += 1
                elif status == "rejected":
                    total_rejected_blocks += 1
                    total_unchanged_blocks += 1
            else:
                status = "skipped_non_translatable"
                reason = "non_translatable"
                draft_txt = src_txt
                cand_txt = final_txt
                is_changed = False

            item_rep = {
                "block_id": b_id,
                "block_type": b_type,
                "is_translatable": is_trans,
                "source": src_txt,
                "draft": draft_txt,
                "candidate": cand_txt,
                "final_text": final_txt,
                "status": status,
                "reason": reason,
                "was_changed": is_changed
            }
            page_data_report.append(item_rep)

            print(f"  Block {b_id} ({b_type}) -> Status: {status} | Changed: {is_changed} | Reason: {reason}")

        all_results[p_str] = {
            "page_time_sec": round(t_page, 2),
            "blocks": page_data_report
        }

    mem_end = get_memory_info()
    acceptance_rate = (total_accepted_blocks / max(1, total_real_blocks)) * 100
    improvement_rate = (total_improved_blocks / max(1, total_real_blocks)) * 100

    summary = {
        "total_real_blocks": total_real_blocks,
        "total_accepted_blocks": total_accepted_blocks,
        "total_improved_blocks": total_improved_blocks,
        "total_unchanged_blocks": total_unchanged_blocks,
        "total_rejected_blocks": total_rejected_blocks,
        "acceptance_rate_pct": round(acceptance_rate, 1),
        "improvement_rate_pct": round(improvement_rate, 1),
        "target_met": acceptance_rate >= 80.0,
        "initial_memory": mem_start,
        "peak_memory": mem_end,
        "results": all_results
    }

    out_path = ROOT_DIR / "debug" / "05_part_d_results_v4.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 70)
    print("PART D LIVE EVALUATION SUMMARY (v4 with Deterministic Rules & Strict Guards)")
    print("=" * 70)
    print(f"Total Real Blocks Tested:   {total_real_blocks}")
    print(f"Total Accepted Blocks:      {total_accepted_blocks}")
    print(f"  - Truly Improved Blocks:  {total_improved_blocks}")
    print(f"  - Unchanged Blocks:       {total_unchanged_blocks}")
    print(f"Total Rejected Blocks:      {total_rejected_blocks}")
    print(f"Acceptance Rate:            {acceptance_rate:.1f}%")
    print(f"Improvement Rate:           {improvement_rate:.1f}%")
    print(f"Memory At Finish:           {mem_end}")
    print(f"Results saved to:           {out_path}")
    print("=" * 70)
    return summary


if __name__ == "__main__":
    run_evaluation()
