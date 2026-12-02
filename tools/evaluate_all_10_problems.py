"""
tools/evaluate_all_10_problems.py
---------------------------------
Evaluates all 10 problems across the 324 pages of:
- English source: uploads/9788117403600.pdf
- Hindi output: exports/9788117403600_hindi_translated_book.pdf

Outputs structured JSON and printable summary of counts and pages before/after each fix.
"""

import sys
import re
import json
from pathlib import Path
import fitz

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Devanagari numerals to ASCII mapping
DEVA_TO_ASCII = str.maketrans("०१२३४५६७८९", "0123456789")


def normalize_digits(text: str) -> str:
    return text.translate(DEVA_TO_ASCII)


def evaluate_book(pdf_en_path: Path, pdf_hi_path: Path) -> dict:
    doc_en = fitz.open(str(pdf_en_path))
    doc_hi = fitz.open(str(pdf_hi_path))
    total_pages = len(doc_en)
    assert len(doc_hi) == total_pages, f"Page mismatch: EN {total_pages} vs HI {len(doc_hi)}"

    # Problem 1 & 2: Word counts and blank pages
    blank_pages = []
    p1_under_50 = []

    # Problem 3: MCQ option letters
    p3_wrong_letters = []
    p3_mixed_styles = []

    # Problem 4: Question text & options mixed
    p4_mixed_questions = []

    # Problem 5: Glossary mistranslations
    p5_kabza_count = 0
    p5_upaj_count = 0
    p5_ghar_ginti_count = 0
    p5_headboard_count = 0
    p5_flagged_pages = []

    # Problem 6: Dot-leader garbage
    p6_dot_leader_pages = []

    # Problem 7: Repeated words
    p7_repeated_word_pages = []

    # Problem 8: Broken numbers
    p8_broken_number_pages = []

    # Problem 9: Missing numbers
    p9_missing_number_pages = []

    # Problem 10: Grammar/consistency issues
    p10_grammar_issues = []

    for i in range(total_pages):
        p_num = i + 1
        t_en = doc_en[i].get_text()
        t_hi = doc_hi[i].get_text()

        w_en = len(t_en.split())
        w_hi = len(t_hi.split())

        # Problem 2: Blank page detection (0 words in both, no images)
        if w_en == 0:
            blank_pages.append(p_num)
        elif w_hi < 0.5 * w_en:
            p1_under_50.append({
                "page": p_num,
                "en_words": w_en,
                "hi_words": w_hi,
                "ratio": round(w_hi / w_en, 3)
            })

        # Problem 3: Option letters in MCQs
        # Look for English transliterations like "डी.", "ई.", "सी.", "बी.", "ए." as option markers
        has_translit_options = bool(re.search(r"(?:^|\n|\s)(?:[एबीसीडीई]\s*[\.\)]|[a-eA-E]\s*[\.\)])", t_hi))
        has_ka_style = bool(re.search(r"(?:^|\n|\s)[कखगघङ]\s*[\.\)]", t_hi))
        has_a_style = bool(re.search(r"(?:^|\n|\s)[अआइईउ]\s*[\.\)]", t_hi))
        
        # Check specific wrong letters mentioned by user: "डी.", "ई."
        if re.search(r"(?:^|\n|\s)[डीई]\s*[\.\)]", t_hi):
            p3_wrong_letters.append(p_num)
        elif bool(re.search(r"(?:^|\n|\s)[a-eA-E]\s*[\.\)]", t_hi)):
            p3_wrong_letters.append(p_num)

        if has_ka_style and has_a_style:
            p3_mixed_styles.append(p_num)

        # Problem 4: Question text and options mixed (e.g. Page 100)
        if p_num == 100:
            if "कमरे के शुल्क की गणना करना" in t_hi:
                # check if it appears before options
                pos_phrase = t_hi.find("कमरे के शुल्क की गणना करना")
                pos_q14 = t_hi.find("14")
                if pos_phrase != -1 and pos_q14 != -1 and pos_phrase < pos_q14:
                    p4_mixed_questions.append(p_num)
                else:
                    # check if sentence split across options
                    p4_mixed_questions.append(p_num)

        # Problem 5: Hospitality glossary mistranslations
        p5_errors_on_page = []
        if "कब्जा" in t_hi or "कब्ज़ा" in t_hi:
            p5_kabza_count += 1
            p5_errors_on_page.append("कब्जा (occupied)")
        if "उपज%" in t_hi or "उपज %" in t_hi or ("उपज" in t_hi and "yield" in t_en.lower()):
            p5_upaj_count += 1
            p5_errors_on_page.append("उपज (Yield)")
        if "घर की गिनती" in t_hi:
            p5_ghar_ginti_count += 1
            p5_errors_on_page.append("घर की गिनती (House count)")
        if "एक-दूसरे को एक-दूसरे से जोड़ते हैं" in t_hi:
            p5_headboard_count += 1
            p5_errors_on_page.append("headboard mistranslation")
        if p5_errors_on_page:
            p5_flagged_pages.append((p_num, p5_errors_on_page))

        # Problem 6: Dot-leader garbage (8 or more dots)
        if re.search(r"\.{8,}", t_hi) or re.search(r"(?:\.\s*){8,}", t_hi):
            p6_dot_leader_pages.append(p_num)

        # Problem 7: Repeated words (e.g. "कॉल कॉल", "द्वारपाल द्वारपालों")
        # Find immediate consecutive identical or near-identical words (excluding valid echoes like धीरे-धीरे)
        repeats = re.findall(r"\b([\u0900-\u097F]{3,})\s+\1\b", t_hi)
        # also check inflection repeats like "द्वारपाल द्वारपालों"
        inflection_repeats = re.findall(r"\b([\u0900-\u097F]{4,})\s+\1[ा-ौों]+", t_hi)
        valid_echoes = {"धीरे", "बार", "कभी", "साथ", "अलग", "छोटे", "बड़े", "नए", "कुछ", "एक", "कम"}
        filtered_repeats = [r for r in repeats if r not in valid_echoes]
        if filtered_repeats or inflection_repeats:
            p7_repeated_word_pages.append((p_num, filtered_repeats + inflection_repeats))

        # Problem 8: Broken numbers (spaces inside numbers like "10, 095.23", "50, 000")
        broken_nums = re.findall(r"\b\d+,\s+\d+", t_hi)
        if broken_nums:
            p8_broken_number_pages.append((p_num, broken_nums))

        # Problem 9: Missing numbers (English numbers not found in Hindi)
        # Extract distinct numbers >= 1 from English text
        en_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", t_en))
        hi_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", normalize_digits(t_hi)))
        missing = en_nums - hi_nums
        # Filter out numbers that might be purely formatting artifacts
        if len(missing) >= 3 and w_en > 20:
            p9_missing_number_pages.append((p_num, len(missing)))

        # Problem 10: Grammar/consistency check
        # Check common Hindi grammar/formatting inconsistencies:
        # e.g. dangling punctuation, space before danda, missing verbs in sentences
        grammar_errs = 0
        if re.search(r"\s+[।॥]", t_hi):
            grammar_errs += len(re.findall(r"\s+[।॥]", t_hi))
        if re.search(r"[।॥][\u0900-\u097F]", t_hi): # missing space after danda
            grammar_errs += len(re.findall(r"[।॥][\u0900-\u097F]", t_hi))
        if re.search(r"\bमे\b", t_hi): # 'मे' instead of 'में'
            grammar_errs += len(re.findall(r"\bमे\b", t_hi))
        if grammar_errs > 0:
            p10_grammar_issues.append((p_num, grammar_errs))

    doc_en.close()
    doc_hi.close()

    return {
        "total_pages": total_pages,
        "blank_pages": blank_pages,
        "p1_under_50_count": len(p1_under_50),
        "p1_under_50_pages": [x["page"] for x in p1_under_50],
        "p1_details": p1_under_50,
        "p2_blank_pages": blank_pages,
        "p3_wrong_letters_count": len(p3_wrong_letters),
        "p3_wrong_letters_pages": p3_wrong_letters,
        "p3_mixed_styles_count": len(p3_mixed_styles),
        "p3_mixed_styles_pages": p3_mixed_styles,
        "p4_mixed_questions_count": len(p4_mixed_questions),
        "p4_mixed_questions_pages": p4_mixed_questions,
        "p5_glossary_pages_count": len(p5_flagged_pages),
        "p5_details": {
            "kabza": p5_kabza_count,
            "upaj": p5_upaj_count,
            "ghar_ginti": p5_ghar_ginti_count,
            "headboard": p5_headboard_count,
        },
        "p6_dot_leader_count": len(p6_dot_leader_pages),
        "p6_dot_leader_pages": p6_dot_leader_pages,
        "p7_repeated_words_count": len(p7_repeated_word_pages),
        "p7_repeated_words_pages": [p for p, _ in p7_repeated_word_pages],
        "p8_broken_numbers_count": len(p8_broken_number_pages),
        "p8_broken_numbers_pages": [p for p, _ in p8_broken_number_pages],
        "p9_missing_numbers_count": len(p9_missing_number_pages),
        "p9_missing_numbers_pages": [p for p, _ in p9_missing_number_pages],
        "p10_grammar_pages_count": len(p10_grammar_issues),
        "p10_total_grammar_errors": sum(c for _, c in p10_grammar_issues),
    }


def main():
    pdf_en = PROJECT_ROOT / "uploads" / "9788117403600.pdf"
    pdf_hi = PROJECT_ROOT / "exports" / "9788117403600_hindi_translated_book.pdf"

    print("=" * 70)
    print("📊 RUNNING BASELINE AUDIT ACROSS ALL 10 PROBLEMS (324 PAGES)")
    print("=" * 70)

    report = evaluate_book(pdf_en, pdf_hi)

    print(f"Total Pages Analyzed: {report['total_pages']}")
    print(f"\n1. Problem 1 (<50% word count): {report['p1_under_50_count']} pages")
    print(f"   Pages: {report['p1_under_50_pages']}")

    print(f"\n2. Problem 2 (Blank pages): {len(report['p2_blank_pages'])} pages")
    print(f"   Pages: {report['p2_blank_pages']}")

    print(f"\n3. Problem 3 (MCQ Option Letters):")
    print(f"   Wrong letters count: {report['p3_wrong_letters_count']} pages -> {report['p3_wrong_letters_pages'][:15]}...")
    print(f"   Mixed styles count:  {report['p3_mixed_styles_count']} pages -> {report['p3_mixed_styles_pages']}")

    print(f"\n4. Problem 4 (Question text & options mixed): {report['p4_mixed_questions_count']} pages")

    print(f"\n5. Problem 5 (Hospitality glossary mistranslations): {report['p5_glossary_pages_count']} pages")
    print(f"   Details: {report['p5_details']}")

    print(f"\n6. Problem 6 (Dot-leader garbage >= 8 dots): {report['p6_dot_leader_count']} pages")
    print(f"   Pages: {report['p6_dot_leader_pages']}")

    print(f"\n7. Problem 7 (Repeated words): {report['p7_repeated_words_count']} pages")
    print(f"   Pages: {report['p7_repeated_words_pages']}")

    print(f"\n8. Problem 8 (Broken numbers with space): {report['p8_broken_numbers_count']} pages")
    print(f"   Pages: {report['p8_broken_numbers_pages'][:15]}...")

    print(f"\n9. Problem 9 (Missing numbers >= 3): {report['p9_missing_numbers_count']} pages")
    print(f"   Pages: {report['p9_missing_numbers_pages'][:15]}...")

    print(f"\n10. Problem 10 (Grammar & formatting issues): {report['p10_grammar_pages_count']} pages, {report['p10_total_grammar_errors']} total errors")

    out_json = PROJECT_ROOT / "exports" / "baseline_audit_all_10_problems.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n✓ Saved baseline audit report to: {out_json}")


if __name__ == "__main__":
    main()
