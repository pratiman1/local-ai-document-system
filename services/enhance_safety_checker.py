"""
services/enhance_safety_checker.py
-----------------------------------
Rigorous safety verification, entity preservation checks, and diff generation
for both offline and online book enhancement:
1. Compares numbers, dates, URLs, email addresses, glossary terms, heading numbers,
   and poem/paragraph line counts between current and enhanced text.
2. Validates target language script, non-emptiness, repetition loop absence, and length sanity.
3. Automatically flags pages where entities differ so they are excluded from bulk acceptance.
4. Generates visual HTML word-diff markup for side-by-side inspection.
5. Provides robust range parsing for flexible page scope specification (e.g. "1-20, 45, 60-80").
"""

import re
import difflib
import html
from typing import List, Dict, Any, Optional, Tuple, Set

from services.number_fidelity import NumberDiff, compare_numbers


def parse_page_ranges(range_str: str, total_pages: int) -> List[int]:
    """
    Parses comma-separated page ranges such as '1-20, 45, 60-80' into a sorted,
    deduplicated list of 1-based page numbers within [1, total_pages].
    Handles whitespace, invalid tokens, and inverted ranges (e.g. '20-1' -> '1-20').
    """
    if not range_str or not range_str.strip():
        return []

    selected: Set[int] = set()
    parts = range_str.split(",")

    for part in parts:
        clean = part.strip()
        if not clean:
            continue

        if "-" in clean:
            sub = clean.split("-")
            if len(sub) == 2:
                try:
                    start = int(sub[0].strip())
                    end = int(sub[1].strip())
                    if start > end:
                        start, end = end, start
                    for p in range(start, end + 1):
                        if 1 <= p <= total_pages:
                            selected.add(p)
                except ValueError:
                    continue
        else:
            try:
                p = int(clean)
                if 1 <= p <= total_pages:
                    selected.add(p)
            except ValueError:
                continue

    return sorted(list(selected))


def extract_urls(text: str) -> List[str]:
    """Extracts web URLs and common domain patterns."""
    if not text:
        return []
    pat = r"https?://[^\s<>'\"]+|\b[a-zA-Z0-9.-]+\.(?:com|org|net|edu|gov|io|ai|in)\b[^\s<>'\"]*"
    return re.findall(pat, text)


def extract_emails(text: str) -> List[str]:
    """Extracts standard email addresses."""
    if not text:
        return []
    pat = r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    return re.findall(pat, text)


def has_repeated_loops(text: str, min_words: int = 3, min_repeats: int = 3) -> bool:
    """Detects degenerate repetitive hallucinations (e.g. repeated sentence loops)."""
    if not text:
        return False
    # Check repeated 3-6 word phrases repeated 3+ times back to back
    pat = r"(\b(?:\w+\s+){2,6}\w+[\s.,!?]+)\1{2,}"
    return bool(re.search(pat, text, flags=re.IGNORECASE))


def has_valid_target_script(text: str, target_lang: str) -> bool:
    """
    Checks that the text contains characters from the target script if target is Indic.
    """
    if not text or not text.strip():
        return True  # Empty pages handled separately

    script_patterns = {
        "hin": r"[\u0900-\u097F]",  # Devanagari
        "mar": r"[\u0900-\u097F]",  # Devanagari
        "tam": r"[\u0B80-\u0BFF]",  # Tamil
        "tel": r"[\u0C00-\u0C7F]",  # Telugu
        "ben": r"[\u0980-\u09FF]",  # Bengali
        "mal": r"[\u0D00-\u0D7F]",  # Malayalam
        "asm": r"[\u0980-\u09FF]",  # Bengali-Assamese
        "guj": r"[\u0A80-\u0AFF]",  # Gujarati
        "kan": r"[\u0C80-\u0CFF]",  # Kannada
        "pan": r"[\u0A00-\u0A7F]",  # Gurmukhi
        "ori": r"[\u0B00-\u0B7F]",  # Odia
        "urd": r"[\u0600-\u06FF]",  # Arabic/Urdu
        "eng": r"[A-Za-z]",          # Latin
    }
    pat = script_patterns.get(target_lang.lower())
    if not pat:
        return True

    # If text contains alphabet words, at least some must match target script
    words = re.findall(r"\w+", text)
    if not words:
        return True
    return bool(re.search(pat, text))


def compute_word_diff(current_text: str, enhanced_text: str) -> Tuple[float, str]:
    """
    Computes percentage of words changed and returns HTML highlighting:
    - Inserted words: green background
    - Deleted words: red struck-through background
    - Unchanged words: normal text
    """
    cur_words = current_text.split()
    enh_words = enhanced_text.split()

    if not cur_words and not enh_words:
        return 0.0, ""
    if not cur_words:
        escaped = html.escape(enhanced_text)
        return 100.0, f'<span style="background-color: #dcfce7; color: #166534;">{escaped}</span>'
    if not enh_words:
        escaped = html.escape(current_text)
        return 100.0, f'<span style="background-color: #fee2e2; color: #991b1b; text-decoration: line-through;">{escaped}</span>'

    matcher = difflib.SequenceMatcher(None, cur_words, enh_words)
    diff_html_parts = []
    changed_words = 0

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            diff_html_parts.append(html.escape(" ".join(cur_words[i1:i2])))
        elif tag == "delete":
            deleted_txt = html.escape(" ".join(cur_words[i1:i2]))
            diff_html_parts.append(f'<span style="background-color: #fee2e2; color: #991b1b; text-decoration: line-through;">{deleted_txt}</span>')
            changed_words += (i2 - i1)
        elif tag == "insert":
            inserted_txt = html.escape(" ".join(enh_words[j1:j2]))
            diff_html_parts.append(f'<span style="background-color: #dcfce7; color: #166534; font-weight: 600;">{inserted_txt}</span>')
            changed_words += (j2 - j1)
        elif tag == "replace":
            deleted_txt = html.escape(" ".join(cur_words[i1:i2]))
            inserted_txt = html.escape(" ".join(enh_words[j1:j2]))
            diff_html_parts.append(f'<span style="background-color: #fee2e2; color: #991b1b; text-decoration: line-through;">{deleted_txt}</span>')
            diff_html_parts.append(f'<span style="background-color: #dcfce7; color: #166534; font-weight: 600;">{inserted_txt}</span>')
            changed_words += max(i2 - i1, j2 - j1)

    total_ref_words = max(len(cur_words), len(enh_words))
    change_pct = round((changed_words / max(1, total_ref_words)) * 100.0, 1)
    diff_html = " ".join(diff_html_parts).replace("\n", "<br>")
    return change_pct, diff_html


_DATE_RE = re.compile(r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}|(?:1\d|20)\d{2}")


def _number_changes(source_text: str, current_text: str, enhanced_text: str, target_lang: str) -> NumberDiff:
    """
    Numbers that the enhanced text lost or invented. The current text is normally the reference, but it
    may itself be a draft with a wrong number, so an output that agrees with the source is also correct.
    """
    diff = compare_numbers(current_text, enhanced_text, target_lang=target_lang)
    source = (source_text or "").strip()
    if not (diff.missing or diff.added) or not source or source == current_text:
        return diff
    from_source = compare_numbers(source, enhanced_text, target_lang=target_lang)
    if not from_source.missing and not from_source.added and any(ch.isdigit() for ch in source):
        return NumberDiff([], [])
    # A number restored from the source is not an invention.
    invented = set(from_source.added)
    return NumberDiff(diff.missing, [n for n in diff.added if n in invented])


class EnhanceSafetyChecker:
    """Comprehensive entity, safety, and regression checker for enhanced book pages."""

    @staticmethod
    def check_safety(
        source_text: str,
        current_text: str,
        enhanced_text: str,
        target_lang: str = "hin",
        glossary_terms: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Executes all safety criteria and categorizes result:
        - quality_hint: 'OK', 'Review suggested', or 'Failed check'
        - is_valid: False if fatal error (script missing, empty, repeated loop, length anomaly)
        - is_flagged: True if entity (numbers, dates, URLs, emails, glossary, lines) altered
        - flags: list of clear human-readable notices explaining the flag
        - change_percent: % of word tokens modified
        - word_diff_html: side-by-side highlighting HTML
        """
        flags: List[str] = []
        is_valid = True
        is_flagged = False

        c_text = (current_text or "").strip()
        e_text = (enhanced_text or "").strip()

        # 1. Non-empty check
        if not e_text and c_text:
            return {
                "is_valid": False,
                "is_flagged": True,
                "quality_hint": "Failed check",
                "flags": ["Enhanced text is empty or blank."],
                "change_percent": 100.0,
                "word_diff_html": '<span style="color: red;">[Empty output]</span>',
            }

        # 2. Repeated loop detection
        if has_repeated_loops(e_text):
            is_valid = False
            is_flagged = True
            flags.append("Repetitive hallucination loop detected in output.")

        # 3. Target script check
        if not has_valid_target_script(e_text, target_lang):
            is_valid = False
            is_flagged = True
            flags.append(f"Output lacks expected {target_lang} script characters.")

        # 4. Length sanity check (not ballooned > 3x or shrunken < 0.35x)
        if len(c_text) >= 30:
            ratio = len(e_text) / float(len(c_text))
            if ratio < 0.35:
                is_valid = False
                is_flagged = True
                flags.append(f"Enhanced text abnormally truncated (length ratio: {ratio:.2f}x).")
            elif ratio > 3.0:
                is_valid = False
                is_flagged = True
                flags.append(f"Enhanced text abnormally expanded (length ratio: {ratio:.2f}x).")

        # 5. Number preservation check (dates and section numbers included)
        missing_nums, added_nums = _number_changes(source_text, c_text, e_text, target_lang)
        if missing_nums:
            is_flagged = True
            flags.append(f"Number mismatch: missing {', '.join(missing_nums)}")
        if added_nums:
            is_flagged = True
            flags.append(f"Unmatched new numbers added: {', '.join(added_nums)}")

        # 6. Date preservation check
        missing_dates = [n for n in missing_nums if _DATE_RE.fullmatch(n)]
        if missing_dates:
            is_flagged = True
            flags.append(f"Date mismatch: missing {', '.join(missing_dates)}")

        # 7. URL & Email preservation check
        c_urls = set(extract_urls(c_text))
        e_urls = set(extract_urls(e_text))
        if c_urls - e_urls:
            is_flagged = True
            flags.append("Web URL missing or modified in enhancement.")

        c_emails = set(extract_emails(c_text))
        e_emails = set(extract_emails(e_text))
        if c_emails - e_emails:
            is_flagged = True
            flags.append("E-mail address missing or modified in enhancement.")

        # 8. Heading numbering preservation check
        if any(re.fullmatch(r"\d+(?:\.\d+)+", n) for n in missing_nums):
            is_flagged = True
            flags.append("Section/heading numbering altered in output.")

        # 9. Verse / Line count check (Preserve stanzas & line breaks)
        c_lines = [l.strip() for l in c_text.splitlines() if l.strip()]
        e_lines = [l.strip() for l in e_text.splitlines() if l.strip()]
        if len(c_lines) >= 3 and abs(len(c_lines) - len(e_lines)) >= max(2, int(len(c_lines) * 0.4)):
            is_flagged = True
            flags.append(f"Verse/line structure changed ({len(e_lines)} lines vs original {len(c_lines)} lines).")

        # 10. Glossary terms preservation check
        if glossary_terms:
            for term in glossary_terms:
                clean_term = term.strip()
                if clean_term and clean_term in c_text and clean_term not in e_text:
                    is_flagged = True
                    flags.append(f"Glossary term '{clean_term}' was omitted or altered.")

        # 11. Compute diff and change percentage
        change_pct, diff_html = compute_word_diff(c_text, e_text)

        # Categorize overall hint
        if not is_valid:
            quality_hint = "Failed check"
        elif is_flagged:
            quality_hint = "Review suggested"
        else:
            quality_hint = "OK"

        return {
            "is_valid": is_valid,
            "is_flagged": is_flagged,
            "quality_hint": quality_hint,
            "flags": flags,
            "change_percent": change_pct,
            "word_diff_html": diff_html,
        }
