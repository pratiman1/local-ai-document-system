"""
translation/quality_checker.py
------------------------------
Honest, un-faked quality and heuristic sanity check indicators for offline processing.
Neither OCR nor Translation can know true accuracy without ground-truth reference text.

Provides:
1. OCR word-level confidence aggregation from Tesseract.
2. Threshold-based page flagging (e.g., < 80% confidence highlighted for review).
3. Translation heuristic sanity checks: output presence, script conversion ratio, length plausibility.
4. Transparent labeling and tooltips informing the user that these are heuristics, not guaranteed accuracy.
"""

import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Any, List, Optional, Union
from config.settings import BASE_DIR, is_server_mode
from translation.domain_profiles import (
    DEFAULT_DOMAIN_PROFILE,
    HOSPITALITY_DOMAIN_PROFILE,
    normalize_domain_profile,
)
from translation.indictrans2_mapping import (
    EXPECTED_SCRIPT_RANGES,
    get_expected_script,
    normalize_language_code,
)
from translation.language_detector import detect_script_from_text, SCRIPT_RANGES


@dataclass
class TranslationSanityReport:
    """Honest heuristic validation of translation output."""
    status: str                 # 'Passed', 'Warning', 'Failed'
    is_empty: bool
    length_ratio: float         # len(translated) / max(1, len(original))
    untranslated_script_ratio: float  # Fraction of characters remaining in source script
    target_script_ratio: float        # Fraction of characters matching target script
    summary: str
    details: str
    tooltip: str = (
        "Basic heuristic sanity check verifying output completeness, script conversion, "
        "and character length ratio. This does NOT guarantee linguistic accuracy."
    )


def evaluate_translation_sanity(
    original_text: str,
    translated_text: str,
    source_lang: str,
    target_lang: str,
) -> TranslationSanityReport:
    """
    Evaluates translation output honestly using automated heuristic checks:
    1. Output is non-empty.
    2. Length ratio is plausible (typically 0.3x to 3.0x).
    3. Source script characters do not overwhelmingly dominate the output.
    """
    orig_clean = original_text.strip() if original_text else ""
    trans_clean = translated_text.strip() if translated_text else ""

    if not trans_clean:
        return TranslationSanityReport(
            status="Failed",
            is_empty=True,
            length_ratio=0.0,
            untranslated_script_ratio=0.0,
            target_script_ratio=0.0,
            summary="Basic check: Empty output",
            details="Translation produced zero characters.",
        )

    # 1. Length ratio check
    len_ratio = len(trans_clean) / max(1, len(orig_clean))

    # 2. Script conversion check (normalized language codes)
    norm_src = normalize_language_code(source_lang)
    norm_tgt = normalize_language_code(target_lang)
    expected_src_script = get_expected_script(norm_src)
    expected_tgt_script = get_expected_script(norm_tgt)

    orig_script, _ = detect_script_from_text(orig_clean)
    trans_script, trans_script_ratio = detect_script_from_text(trans_clean)

    # Calculate remaining characters in source script ONLY when source and target scripts differ
    src_script_name = expected_src_script or orig_script
    same_script_pair = (
        norm_src == norm_tgt
        or (expected_src_script is not None and expected_src_script == expected_tgt_script)
    )
    source_script_range = EXPECTED_SCRIPT_RANGES.get(src_script_name) or SCRIPT_RANGES.get(orig_script)

    untranslated_chars = 0
    total_letters = 0

    if not same_script_pair and source_script_range:
        start, end = source_script_range
        for ch in trans_clean:
            if ch.isalpha():
                total_letters += 1
                code_pt = ord(ch)
                if src_script_name == "Latin":
                    if (0x0041 <= code_pt <= 0x005A) or (0x0061 <= code_pt <= 0x007A):
                        untranslated_chars += 1
                elif start <= code_pt <= end:
                    untranslated_chars += 1

    untranslated_ratio = untranslated_chars / max(1, total_letters)

    # Evaluation Rules
    warnings = []
    if len_ratio < 0.25:
        warnings.append(f"Output is unusually short ({len_ratio:.2f}x of original)")
    elif len_ratio > 3.5:
        warnings.append(f"Output is unusually long ({len_ratio:.2f}x of original)")

    # Never flag Latin characters when target language IS English (Latin)
    if not same_script_pair and untranslated_ratio > 0.40:
        if not (expected_tgt_script == "Latin" and src_script_name == "Latin"):
            warnings.append(f"High untranslated source script remaining ({int(untranslated_ratio*100)}%)")

    if not warnings:
        status = "Passed"
        summary = f"Basic check: Passed ({len_ratio:.1f}x length, script converted)"
        details = f"Output length ratio: {len_ratio:.2f}x. Dominant script: {trans_script}."
    else:
        status = "Warning"
        summary = f"Basic check: Review Recommended"
        details = " • ".join(warnings)

    return TranslationSanityReport(
        status=status,
        is_empty=False,
        length_ratio=round(len_ratio, 2),
        untranslated_script_ratio=round(untranslated_ratio, 2),
        target_script_ratio=round(trans_script_ratio, 2),
        summary=summary,
        details=details,
    )


def compute_document_ocr_confidence(pages: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Computes real aggregate OCR confidence across all pages and identifies
    pages falling below the quality threshold for user inspection.
    """
    ocr_pages = [p for p in pages if p.get("source") == "ocr"]
    if not ocr_pages:
        return {
            "has_ocr": False,
            "document_confidence": 100.0,
            "display_str": "All digital text (100% digital extraction)",
            "low_confidence_pages": [],
        }

    total_conf = 0.0
    valid_count = 0
    low_conf_pages: List[int] = []

    for p in ocr_pages:
        conf = p.get("ocr_confidence", 0.0)
        p_num = p.get("page_number", 1)
        if conf > 0:
            total_conf += conf
            valid_count += 1
        if conf < 80.0:
            low_conf_pages.append(p_num)

    avg_conf = total_conf / max(1, valid_count)
    conf_pct = int(round(avg_conf))

    if low_conf_pages:
        low_list_str = ", ".join(f"Page {n}" for n in low_conf_pages[:5])
        if len(low_conf_pages) > 5:
            low_list_str += f" (+{len(low_conf_pages)-5} more)"
        display_str = f"OCR Confidence: {conf_pct}% (⚠️ Low confidence on: {low_list_str})"
    else:
        display_str = f"OCR Confidence: {conf_pct}% (All pages ≥ 80%)"

    return {
        "has_ocr": True,
        "document_confidence": avg_conf,
        "display_str": display_str,
        "low_confidence_pages": low_conf_pages,
    }


# =========================================================================
# STEP 3 & STEP 5: HINDI QUALITY CHECKER & HUMAN REVIEW FLAGGING
# =========================================================================

@dataclass
class QualityIssue:
    category: str      # 'forbidden_term', 'formatting_error', 'entity_mismatch', 'dangling_word'
    description: str
    snippet: str
    severity: str = "warning"  # 'warning', 'error'


@dataclass
class HindiQualityReport:
    """Detailed quality validation report for English-to-Hindi textbook translation."""
    is_valid: bool
    issues: List[QualityIssue] = field(default_factory=list)
    forbidden_terms_found: List[str] = field(default_factory=list)
    formatting_errors_found: List[str] = field(default_factory=list)
    entity_mismatches_found: List[str] = field(default_factory=list)
    missing_nouns_found: List[str] = field(default_factory=list)
    page_number: int = 1


def resolve_human_review_log_path(
    file_path: Optional[Union[str, Path]] = None,
) -> Optional[Path]:
    """
    Resolves the destination path for human review flag logging.

    Precedence:
    1. Explicit `file_path` parameter.
    2. `HUMAN_REVIEW_LOG_PATH` environment variable (if non-empty).
    3. In server mode (APP_EXECUTION_MODE=server): returns None (disabled by default
       to prevent writing sensitive customer document text into a shared server log).
    4. In desktop mode: defaults to `BASE_DIR / "human_review_flags.md"`.

    Future multi-tenant note:
    Full tenant-specific review logging should store flags per `(tenant_id, job_id)`
    in isolated storage or an encrypted database table with retention/TTL and RBAC.
    """
    if file_path is not None:
        raw = str(file_path).strip()
        return Path(raw) if raw else None

    env_path = (os.environ.get("HUMAN_REVIEW_LOG_PATH") or "").strip()
    if env_path:
        return Path(env_path)

    if is_server_mode():
        return None

    return BASE_DIR / "human_review_flags.md"


def log_human_review_flag(
    page_number: int,
    reason: str,
    details: str = "",
    file_path: Optional[Union[str, Path]] = None,
    include_sensitive_details: Optional[bool] = None,
) -> bool:
    """
    Appends an issue requiring human review to the configured review log destination.
    Ensures safe formatting without Markdown table breakage.

    - Desktop mode: defaults to `BASE_DIR / "human_review_flags.md"` with details included.
    - Server mode: disabled unless `file_path` or `HUMAN_REVIEW_LOG_PATH` is explicitly
      configured; redacts raw source text snippets by default (`include_sensitive_details=False`)
      so sensitive customer text is not written to a shared server log.
    """
    path = resolve_human_review_log_path(file_path=file_path)
    if path is None:
        return False

    server_mode = is_server_mode()
    allow_sensitive = (not server_mode) if include_sensitive_details is None else bool(include_sensitive_details)

    if not path.exists():
        header = (
            "# Human Review Flags\n\n"
            "This file records items flagged for human review during document processing and translation.\n\n"
            "| Timestamp | Page | Category / Reason | Details / Snippet |\n"
            "|---|---|---|---|\n"
        )
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(header, encoding="utf-8")
        except Exception:
            return False

    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    reason_clean = str(reason).replace("|", "\\|").replace("\n", " ").strip()
    if allow_sensitive:
        details_clean = str(details).replace("|", "\\|").replace("\n", " ").strip()
        if len(details_clean) > 200:
            details_clean = details_clean[:197] + "..."
    else:
        # Scrub quoted document snippets from reason and omit raw details in server mode
        reason_clean = re.sub(r"'[^']*'", "'[REDACTED]'", reason_clean)
        reason_clean = re.sub(r'"[^"]*"', '"[REDACTED]"', reason_clean)
        details_clean = "[REDACTED_IN_SERVER_MODE]"

    page_str = f"Page {page_number}" if page_number > 0 else "System / Router"
    line = f"| {ts} | {page_str} | {reason_clean} | `{details_clean}` |\n"
    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write(line)
        return True
    except Exception:
        return False


def check_hindi_quality(
    original_text: str,
    hindi_text: str,
    page_number: int = 1,
    auto_log_flags: bool = True,
    log_file_path: Optional[Union[str, Path]] = None,
    *,
    target_lang: str = "hin",
    domain_profile: str = HOSPITALITY_DOMAIN_PROFILE,
) -> HindiQualityReport:
    """
    Runtime quality validator for Hindi (`target_lang == "hin"`) translations.
    - Strictly gated: if `normalize_language_code(target_lang) != "hin"`, returns a
      neutral valid report immediately without running Hindi or Devanagari checks.
    - Hospitality forbidden-term checks and hospitality noun checks execute ONLY
      when `domain_profile == "hospitality"`.
    - General Hindi formatting, Devanagari script, nukta, and entity preservation checks
      execute for all Hindi documents.
    """
    if normalize_language_code(target_lang) != "hin":
        return HindiQualityReport(is_valid=True, page_number=page_number)

    profile = normalize_domain_profile(domain_profile, default=HOSPITALITY_DOMAIN_PROFILE)
    orig = original_text or ""
    hi = hindi_text or ""

    issues: List[QualityIssue] = []
    forbidden_terms_found: List[str] = []
    formatting_errors_found: List[str] = []
    entity_mismatches_found: List[str] = []

    if not hi.strip():
        return HindiQualityReport(
            is_valid=False,
            issues=[QualityIssue("empty_output", "Translated Hindi text is empty", "", "error")],
            page_number=page_number,
        )

    # 1. FORBIDDEN TERMS CHECKS (Hospitality Domain Profile Only)
    # -----------------------------------------------------------
    if profile == HOSPITALITY_DOMAIN_PROFILE:
        # सामने का कार्यालय / सामने के कार्यालय / अग्रिम कार्यालय (Front Office)
        if re.search(r"(?:सामने क[ाेी] कार्यालय|अग्रिम\s+कार्यालय)", hi):
            m = re.search(r"(?:सामने क[ाेी] कार्यालय|अग्रिम\s+कार्यालय)", hi)
            matched_str = m.group(0) if m else "सामने का कार्यालय"
            forbidden_terms_found.append(matched_str)
            issues.append(QualityIssue(
                "forbidden_term",
                f"Forbidden literal translation of Front Office: '{matched_str}' (use 'फ्रंट ऑफिस')",
                matched_str,
                "error",
            ))

        # नगरपालिका खाता बही (City Ledger)
        if re.search(r"नगर\s*पालिका\s*खाता\s*बही|नगरपालिका\s*खाताबही", hi):
            m = re.search(r"नगर\s*पालिका\s*खाता\s*बही|नगरपालिका\s*खाताबही", hi)
            matched_str = m.group(0) if m else "नगरपालिका खाता बही"
            forbidden_terms_found.append(matched_str)
            issues.append(QualityIssue(
                "forbidden_term",
                f"Forbidden literal translation of City Ledger: '{matched_str}' (use 'सिटी लेजर')",
                matched_str,
                "error",
            ))

        # सामने की मेज (Front Desk)
        if "सामने की मेज" in hi:
            forbidden_terms_found.append("सामने की मेज")
            issues.append(QualityIssue(
                "forbidden_term",
                "Forbidden literal translation of Front Desk: 'सामने की मेज' (use 'फ्रंट डेस्क')",
                "सामने की मेज",
                "error",
            ))

        # संचालक where operator is meant
        if "संचालक" in hi and re.search(r"\b(?:switchboard\s+)?operator\b", orig, re.IGNORECASE):
            forbidden_terms_found.append("संचालक (operator)")
            m = re.search(r"([^।\n]{0,25}संचालक[^।\n]{0,25})", hi)
            snippet = m.group(1).strip() if m else "संचालक"
            issues.append(QualityIssue(
                "forbidden_term",
                "Forbidden translation of operator as 'संचालक' (use 'ऑपरेटर')",
                snippet,
                "error",
            ))

        # आगंतुक where guest is meant (hospitality standard requires अतिथि for guest, आगंतुक for visitor)
        if "आगंतुक" in hi and re.search(r"\bguests?\b", orig, re.IGNORECASE) and not re.search(r"\bvisitors?\b", orig, re.IGNORECASE):
            forbidden_terms_found.append("आगंतुक (where guest is meant)")
            m = re.search(r"([^।\n]{0,25}आगंतुक[^।\n]{0,25})", hi)
            snippet = m.group(1).strip() if m else "आगंतुक"
            issues.append(QualityIssue(
                "forbidden_term",
                "Inconsistent term 'आगंतुक' for guest (hospitality standard requires 'अतिथि')",
                snippet,
                "warning",
            ))

        # कब्जा / कब्ज़ा in occupancy context
        if re.search(r"(?:कब्जा|कब्ज़ा)", hi):
            if re.search(r"\b(?:occupan|occupy|room occupancy|hotel occupancy)\w*", orig, re.IGNORECASE) or "कक्ष कब्जा" in hi or "कक्ष कब्ज़ा" in hi:
                forbidden_terms_found.append("कब्जा/कब्ज़ा (occupancy)")
                m = re.search(r"([^।\n]{0,25}(?:कब्जा|कब्ज़ा)[^।\n]{0,25})", hi)
                snippet = m.group(1).strip() if m else "कब्जा"
                issues.append(QualityIssue(
                    "forbidden_term",
                    "Forbidden translation in occupancy context: 'कब्जा / कब्ज़ा' (use 'कक्ष अधिभोग' or 'अधिभोग')",
                    snippet,
                    "error",
                ))

        # उपज in yield context
        if "उपज" in hi:
            if re.search(r"\byield\b", orig, re.IGNORECASE) or "राजस्व उपज" in hi:
                forbidden_terms_found.append("उपज (yield)")
                m = re.search(r"([^।\n]{0,25}उपज[^।\n]{0,25})", hi)
                snippet = m.group(1).strip() if m else "उपज"
                issues.append(QualityIssue(
                    "forbidden_term",
                    "Forbidden translation in yield context: 'उपज' (use 'यील्ड' or 'राजस्व प्राप्ति')",
                    snippet,
                    "error",
                ))

        # कबूतर (pigeon hole in hotel key rack context)
        if "कबूतर" in hi:
            forbidden_terms_found.append("कबूतर")
            m = re.search(r"([^।\n]{0,25}कबूतर[^।\n]{0,25})", hi)
            snippet = m.group(1).strip() if m else "कबूतर"
            issues.append(QualityIssue(
                "forbidden_term",
                "Forbidden literal translation of Pigeon Hole: 'कबूतर' (use 'पिजन होल (रैक का खाना)')",
                snippet,
                "error",
            ))

        # दरवाजे की नोक / दरवाज़े की नोक (doorknob)
        if "दरवाजे की नोक" in hi or "दरवाज़े की नोक" in hi:
            forbidden_terms_found.append("दरवाजे की नोक")
            issues.append(QualityIssue(
                "forbidden_term",
                "Forbidden literal translation of Doorknob: 'दरवाजे की नोक' (use 'दरवाज़े का हैंडल')",
                "दरवाजे की नोक",
                "error",
            ))

        # घर में रहने वाले / घर में रहने वाला (in-house guest)
        if re.search(r"घर में रहने वाले|घर में रहने वाला", hi):
            forbidden_terms_found.append("घर में रहने वाले")
            m = re.search(r"([^।\n]{0,25}घर में रहने वाल[ेा][^।\n]{0,25})", hi)
            snippet = m.group(1).strip() if m else "घर में रहने वाले"
            issues.append(QualityIssue(
                "forbidden_term",
                "Forbidden literal translation of in-house guest: 'घर में रहने वाले' (use 'होटल में ठहरा हुआ अतिथि' or 'अतिथि')",
                snippet,
                "error",
            ))

        # घर का टेलीफोन / घर के टेलीफोन (house telephone)
        if re.search(r"घर क[ाे] टेलीफोन", hi):
            forbidden_terms_found.append("घर का टेलीफोन")
            m = re.search(r"([^।\n]{0,25}घर क[ाे] टेलीफोन[^।\n]{0,25})", hi)
            snippet = m.group(1).strip() if m else "घर का टेलीफोन"
            issues.append(QualityIssue(
                "forbidden_term",
                "Forbidden literal translation of house telephone: 'घर का टेलीफोन' (use 'हाउस फ़ोन (होटल का आंतरिक फ़ोन)')",
                snippet,
                "error",
            ))

        # सत्र where chapter is meant
        if re.search(r"(?:इस सत्र में|सत्र\s+\d+)", hi):
            if re.search(r"\b(?:chapter|in this chapter)\b", orig, re.IGNORECASE):
                forbidden_terms_found.append("सत्र (chapter)")
                m = re.search(r"([^।\n]{0,25}(?:इस सत्र में|सत्र \d+)[^।\n]{0,25})", hi)
                snippet = m.group(1).strip() if m else "सत्र"
                issues.append(QualityIssue(
                    "forbidden_term",
                    "Forbidden mistranslation of chapter as 'सत्र' (use 'अध्याय')",
                    snippet,
                    "error",
                ))

    # 2. FORMATTING AND TOKEN ANOMALIES
    # ---------------------------------
    # Stray dot-leader runs (4 or more dots)
    dot_match = re.search(r"\.{4,}", hi)
    if dot_match:
        formatting_errors_found.append("stray_dot_leaders")
        issues.append(QualityIssue(
            "formatting_error",
            "Stray dot-leader run (4+ consecutive dots) survived in text",
            dot_match.group(0),
            "warning",
        ))

    # Spaced section numbers like "1. 2" or "1.  1"
    spaced_num = re.search(r"\b(\d+)\.\s+(\d+)\b", hi)
    if spaced_num:
        formatting_errors_found.append("spaced_number")
        issues.append(QualityIssue(
            "formatting_error",
            f"Spaced section number detected: '{spaced_num.group(0)}' (should be glued, e.g. '{spaced_num.group(1)}.{spaced_num.group(2)}')",
            spaced_num.group(0),
            "warning",
        ))

    # Empty quote tokens
    empty_quote = re.search(r'""|\'\'|“\s*”|‘\s*’', hi)
    if empty_quote:
        formatting_errors_found.append("empty_quote")
        issues.append(QualityIssue(
            "formatting_error",
            "Empty quotation token detected",
            empty_quote.group(0),
            "warning",
        ))

    # Unbalanced brackets and quotes
    for open_b, close_b, name in [
        ("(", ")", "parentheses"),
        ("[", "]", "square brackets"),
        ("{", "}", "curly braces"),
        ("“", "”", "curly double quotes"),
        ("‘", "’", "curly single quotes"),
    ]:
        if hi.count(open_b) != hi.count(close_b):
            formatting_errors_found.append(f"unbalanced_{name}")
            issues.append(QualityIssue(
                "formatting_error",
                f"Unbalanced {name} detected: {hi.count(open_b)} opening vs {hi.count(close_b)} closing",
                f"{open_b}...{close_b}",
                "warning",
            ))

    if hi.count('"') % 2 != 0:
        formatting_errors_found.append("unbalanced_straight_quotes")
        issues.append(QualityIssue(
            "formatting_error",
            "Unbalanced straight double quotes (\") detected",
            "\"",
            "warning",
        ))

    # Dangling connector words at sentence end
    dangling_match = re.search(r"(?:^|\s)(के|का|की|और|तथा|या|में|से|पर|को|ने|कि)\s*[।\.\?!]", hi)
    if dangling_match:
        formatting_errors_found.append("dangling_word")
        issues.append(QualityIssue(
            "dangling_word",
            f"Sentence ends with dangling connector word: '{dangling_match.group(1)}'",
            dangling_match.group(0).strip(),
            "warning",
        ))

    # Untranslated English paragraph detection
    for para in hi.split("\n\n"):
        p_clean = para.strip()
        words = p_clean.split()
        if len(words) >= 4:
            latin_count = len(re.findall(r"[a-zA-Z]", p_clean))
            total_alpha = len(re.findall(r"[\u0900-\u097Fa-zA-Z]", p_clean))
            if total_alpha > 0 and (latin_count / total_alpha) > 0.60:
                formatting_errors_found.append("untranslated_paragraph")
                issues.append(QualityIssue(
                    "formatting_error",
                    f"English paragraph left untranslated in output: '{p_clean[:60]}...'",
                    p_clean[:80],
                    "error",
                ))
                break

    # Nukta consistency checks for common words
    nukta_recommendations = [
        (r"\bआवाज\b", "आवाज़"),
        (r"\bज्यादा\b", "ज़्यादा"),
        (r"\bफोन\b", "फ़ोन"),
    ]
    for non_nukta_pat, nukta_form in nukta_recommendations:
        m = re.search(non_nukta_pat, hi)
        if m:
            formatting_errors_found.append("nukta_inconsistency")
            issues.append(QualityIssue(
                "formatting_error",
                f"Nukta inconsistency: found plain form '{m.group(0)}' (recommended: '{nukta_form}')",
                m.group(0),
                "warning",
            ))

    # 3. ENTITY PRESERVATION CHECKS
    # -----------------------------
    # ISBN check
    orig_isbns = re.findall(r"\b(?:97[89][-\s]?)?[0-9]{1,5}[-\s]?[0-9]+[-\s]?[0-9]+[-\s]?[0-9X]\b", orig)
    # Filter only genuine ISBNs (>= 10 digits when stripped)
    valid_orig_isbns = [isbn for isbn in orig_isbns if len(re.sub(r"[-\s]", "", isbn)) in (10, 13)]
    for isbn in valid_orig_isbns:
        norm_isbn = re.sub(r"[-\s]", "", isbn)
        norm_hi = re.sub(r"[-\s]", "", hi)
        if norm_isbn not in norm_hi:
            entity_mismatches_found.append(f"ISBN:{isbn}")
            issues.append(QualityIssue(
                "entity_mismatch",
                f"ISBN '{isbn}' present in English source was missing or corrupted in Hindi translation",
                isbn,
                "error",
            ))

    # Email addresses
    orig_emails = re.findall(r"[\w\.-]+@[\w\.-]+\.[a-zA-Z]{2,}", orig)
    for email in set(orig_emails):
        if email.lower() not in hi.lower():
            entity_mismatches_found.append(f"Email:{email}")
            issues.append(QualityIssue(
                "entity_mismatch",
                f"Email '{email}' present in English source was missing or corrupted in Hindi translation",
                email,
                "error",
            ))

    # URLs / Websites
    orig_urls = re.findall(r"(?:https?://|www\.)[^\s,;]+", orig)
    for url in set(orig_urls):
        clean_url = url.rstrip(".")
        if clean_url.lower() not in hi.lower():
            entity_mismatches_found.append(f"URL:{clean_url}")
            issues.append(QualityIssue(
                "entity_mismatch",
                f"URL '{clean_url}' present in English source was missing or corrupted in Hindi translation",
                clean_url,
                "error",
            ))

    # LC (Library of Congress) and DDC classification numbers
    orig_lc = re.findall(r"\b[A-Z]{1,3}\s*\d{3,4}(?:\.[A-Z0-9]+)?\b", orig)
    for lc in set(orig_lc):
        if lc not in hi and re.sub(r"\s+", "", lc) not in re.sub(r"\s+", "", hi):
            entity_mismatches_found.append(f"LC:{lc}")
            issues.append(QualityIssue(
                "entity_mismatch",
                f"Classification code '{lc}' present in English source was missing in Hindi translation",
                lc,
                "warning",
            ))

    # 4. CONTENT NOUN PRESERVATION / MISSING MEANING GUARD (Hospitality Profile Only)
    # -------------------------------------------------------------------------------
    missing_nouns_found: List[str] = []
    if profile == HOSPITALITY_DOMAIN_PROFILE:
        KEY_CONTENT_NOUN_STEMS = {
            "responsibility": ["जिम्मेदारी", "उत्तरदायित्व", "दायित्व", "जिम्मेदारियों"],
            "accountability": ["जवाबदेही", "उत्तरदायित्व", "दायित्व"],
            "communication": ["संचार", "बातचीत"],
            "duties": ["कर्तव्य", "कर्तव्यों", "काम", "दायित्व"],
            "structure": ["संरचना", "ढांचा", "ढांचे"],
            "organization": ["संगठन", "संगठनात्मक"],
            "supervisors": ["पर्यवेक्षक", "पर्यवेक्षकों"],
            "management": ["प्रबंधन", "प्रबंधक"],
            "workers": ["कार्यकर्ता", "कर्मचारी", "मजदूर"],
            "objectives": ["उद्देश्य", "उद्देश्यों", "लक्ष्य"],
            "diagram": ["आरेख", "चित्र"],
            "chart": ["चार्ट"],
            "reservation": ["आरक्षण", "रिजर्वेशन"],
            "registration": ["पंजीकरण", "रजिस्ट्रेशन"],
            "operator": ["ऑपरेटर", "संचालक"],
            "visitor": ["आगंतुक", "आगंतुकों"],
            "visitors": ["आगंतुकों", "आगंतुक"],
            "guest": ["अतिथि", "अतिथियों", "मेहमान"],
            "guests": ["अतिथियों", "अतिथि", "मेहमानों"],
            "desk": ["डेस्क"],
            "rack": ["रैक"],
            "key": ["चाबी", "कुंजी", "की"],
            "keys": ["चाबियां", "चाबियों", "चाबी"],
            "room": ["कमरा", "कमरे", "कक्ष"],
            "rooms": ["कमरों", "कक्षों", "कमरे"],
        }

        for en_noun, hi_stems in KEY_CONTENT_NOUN_STEMS.items():
            if re.search(rf"\b{re.escape(en_noun)}\b", orig, re.IGNORECASE):
                if not any(stem in hi for stem in hi_stems):
                    missing_nouns_found.append(en_noun)
                    issues.append(QualityIssue(
                        "missing_noun",
                        f"Key source noun '{en_noun}' has no Hindi counterpart in translated text",
                        en_noun,
                        "warning",
                    ))

    is_valid = (len(forbidden_terms_found) == 0 and len(issues) == 0)

    # Automatically log issues to configured human review destination if requested
    if auto_log_flags and issues:
        for iss in issues:
            log_human_review_flag(
                page_number=page_number,
                reason=f"[{iss.category.upper()}] {iss.description}",
                details=iss.snippet,
                file_path=log_file_path,
            )

    return HindiQualityReport(
        is_valid=is_valid,
        issues=issues,
        forbidden_terms_found=forbidden_terms_found,
        formatting_errors_found=formatting_errors_found,
        entity_mismatches_found=entity_mismatches_found,
        missing_nouns_found=missing_nouns_found,
        page_number=page_number,
    )


def check_translation_quality(
    original_text: str,
    translated_text: str,
    source_lang: str,
    target_lang: str,
    page_number: int = 1,
    domain_profile: str = DEFAULT_DOMAIN_PROFILE,
    auto_log_flags: bool = True,
    log_file_path: Optional[Union[str, Path]] = None,
) -> HindiQualityReport:
    """
    Language-aware translation quality checker:
    - Delegates to `check_hindi_quality` ONLY when `normalize_language_code(target_lang) == "hin"`.
    - For English and other Indian target languages, runs language-neutral formatting
      and entity-preservation checks (never running Devanagari/Hindi rules and never
      rejecting English Latin output for containing Latin characters).
    """
    norm_tgt = normalize_language_code(target_lang)
    profile = normalize_domain_profile(domain_profile, default=DEFAULT_DOMAIN_PROFILE)

    if norm_tgt == "hin":
        return check_hindi_quality(
            original_text,
            translated_text,
            page_number=page_number,
            auto_log_flags=auto_log_flags,
            log_file_path=log_file_path,
            target_lang="hin",
            domain_profile=profile,
        )

    orig = original_text or ""
    trans = translated_text or ""
    issues: List[QualityIssue] = []
    formatting_errors_found: List[str] = []
    entity_mismatches_found: List[str] = []

    if not trans.strip():
        return HindiQualityReport(
            is_valid=False,
            issues=[QualityIssue("empty_output", "Translated output is empty", "", "error")],
            page_number=page_number,
        )

    # Language-neutral formatting checks
    dot_match = re.search(r"\.{4,}", trans)
    if dot_match:
        formatting_errors_found.append("stray_dot_leaders")
        issues.append(QualityIssue("formatting_error", "Stray dot-leader run detected", dot_match.group(0), "warning"))

    for open_b, close_b, name in [("(", ")", "parentheses"), ("[", "]", "square brackets"), ("{", "}", "curly braces")]:
        if trans.count(open_b) != trans.count(close_b):
            formatting_errors_found.append(f"unbalanced_{name}")
            issues.append(QualityIssue("formatting_error", f"Unbalanced {name} detected", f"{open_b}...{close_b}", "warning"))

    # Language-neutral entity preservation (ISBN, Email, URL)
    orig_isbns = re.findall(r"\b(?:97[89][-\s]?)?[0-9]{1,5}[-\s]?[0-9]+[-\s]?[0-9]+[-\s]?[0-9X]\b", orig)
    for isbn in [i for i in orig_isbns if len(re.sub(r"[-\s]", "", i)) in (10, 13)]:
        if re.sub(r"[-\s]", "", isbn) not in re.sub(r"[-\s]", "", trans):
            entity_mismatches_found.append(f"ISBN:{isbn}")
            issues.append(QualityIssue("entity_mismatch", f"ISBN '{isbn}' missing in translated output", isbn, "error"))

    for email in set(re.findall(r"[\w\.-]+@[\w\.-]+\.[a-zA-Z]{2,}", orig)):
        if email.lower() not in trans.lower():
            entity_mismatches_found.append(f"Email:{email}")
            issues.append(QualityIssue("entity_mismatch", f"Email '{email}' missing in translated output", email, "error"))

    for url in set(re.findall(r"(?:https?://|www\.)[^\s,;]+", orig)):
        clean_url = url.rstrip(".")
        if clean_url.lower() not in trans.lower():
            entity_mismatches_found.append(f"URL:{clean_url}")
            issues.append(QualityIssue("entity_mismatch", f"URL '{clean_url}' missing in translated output", clean_url, "error"))

    # Script check for non-English Indic target languages (never rejects Latin for target_lang == 'eng')
    expected_script = get_expected_script(norm_tgt)
    if expected_script and expected_script != "Latin":
        script_range = EXPECTED_SCRIPT_RANGES.get(expected_script)
        if script_range:
            s_lo, s_hi = script_range
            for para in trans.split("\n\n"):
                p_clean = para.strip()
                if len(p_clean.split()) >= 4:
                    latin_count = len(re.findall(r"[A-Za-z]", p_clean))
                    target_count = sum(1 for ch in p_clean if s_lo <= ord(ch) <= s_hi)
                    total = latin_count + target_count
                    if total > 0 and (latin_count / total) > 0.60:
                        formatting_errors_found.append("untranslated_paragraph")
                        issues.append(QualityIssue(
                            "formatting_error",
                            f"Untranslated Latin paragraph detected for target '{norm_tgt}'",
                            p_clean[:80],
                            "error",
                        ))
                        break

    is_valid = len(issues) == 0
    if auto_log_flags and issues:
        for iss in issues:
            log_human_review_flag(
                page_number=page_number,
                reason=f"[{iss.category.upper()}] {iss.description}",
                details=iss.snippet,
                file_path=log_file_path,
            )

    return HindiQualityReport(
        is_valid=is_valid,
        issues=issues,
        forbidden_terms_found=[],
        formatting_errors_found=formatting_errors_found,
        entity_mismatches_found=entity_mismatches_found,
        missing_nouns_found=[],
        page_number=page_number,
    )


_PREVIEW_CUT_MIN_LEN = 1185
_PREVIEW_CUT_MAX_LEN = 1215
# Two dots at the end are the printed mark of some books.
_NEAR_THE_END = 150
_SOURCE_TRAILING_ELLIPSIS_RE = re.compile(r"(?:\.\.|…)\s*[\"')\]»”’]*$")


def _matches_1200_preview_cut_signature(cleaned_text: str) -> bool:
    """
    Detects the exact signature produced by `_truncate_preview(text, limit=1200)`:
    `cleaned[:1200].rstrip() + " …"` (~1,190–1,210 characters ending in space + U+2026 ellipsis).
    """
    n = len(cleaned_text)
    return _PREVIEW_CUT_MIN_LEN <= n <= _PREVIEW_CUT_MAX_LEN and cleaned_text.endswith(" …")


def _single_quotation_runs_on(source: str) -> bool:
    """Whether a quotation in single marks is still open at the end. An apostrophe may look like a closing mark."""
    opened = [m.start() for m in re.finditer(r"(?<![^\s(\[“\"—–-])['‘](?=\w)", source)]
    closed = [m.start() for m in re.finditer(r"(?<=\S)['’](?!\w)", source)]
    return bool(opened) and opened[-1] > max(closed, default=-1)


def without_added_ellipsis(text: str, source: str) -> str:
    """
    Removes a "…" that the model added because the printed page starts or stops in the middle of a sentence.
    A text much shorter than its page keeps the closing mark, because there it can mean that the text was cut off.
    """
    if not re.search(r"\.\.|…", source):
        # The page number and a running header may stand before the first words.
        text = re.sub(r"\A(\s*(?:[^\n]{1,80}\n\s*){0,2})(?:\.{3,}|…)\s*(?=\w)", r"\1", text)
    t, s = text.rstrip(), source.rstrip()
    mark = re.search(r"\s*(?:\.{3,}|…)\s*([\"'”’»]*)$", t)
    stops_mid_sentence = bool(s) and (s[-1].isalnum() or s[-1] in ",;-–—")
    if not mark or not stops_mid_sentence or mark.start() < 0.6 * len(s) or _matches_1200_preview_cut_signature(t):
        return text
    body, closing = t[: mark.start()], mark.group(1)
    # A quotation that runs on to the next page is not closed here.
    runs_on = s.count("“") > s.count("”") or s.count('"') % 2 == 1 or _single_quotation_runs_on(s)
    return body if runs_on else body + closing


def looks_truncated(text: Optional[str], source: Optional[str] = None) -> bool:
    """
    Returns True if `text` appears truncated (either cut at ~1,200 chars by `_truncate_preview`,
    ending in a synthetic ellipsis absent from `source`, or < 30% of `source` length when
    `source` has >= 8 words). Avoids false positives on real prose legitimately ending in `...`/`…`.
    """
    t = str(text or "").strip()
    s = str(source or "").strip() if source is not None else ""

    if not s:
        if not t:
            return False
        return _matches_1200_preview_cut_signature(t)

    # Note: in legacy pre-fix PageQueueStore JSONs, `original_text` itself was ALSO cut by
    # `_truncate_preview` (`len ~ 1202` ending in `" …"`). Never let a preview-cut `source`
    # excuse a preview-cut `text`.
    if _matches_1200_preview_cut_signature(t) and _matches_1200_preview_cut_signature(s):
        return True

    s_ends_ellipsis = bool(_SOURCE_TRAILING_ELLIPSIS_RE.search(s)) or bool(
        re.search(r"\b(?:contd|continued)\s*(?:\.\.\.|…)", s, re.IGNORECASE)
    )
    t_ends_ellipsis = t.endswith(" …") or t.endswith("...") or t.endswith("…")
    if t_ends_ellipsis and not s_ends_ellipsis:
        # Below the last sentence the page may still hold a formula or a page number.
        near_the_end = bool(re.search(r"\.{3}|…|(?:\. ){2}\.", s[-_NEAR_THE_END:])) and len(t) >= 0.6 * len(s)
        if not near_the_end or _matches_1200_preview_cut_signature(t):
            return True

    s_words = s.split()
    if len(s_words) >= 8:
        if not t:
            return True
        s_norm_len = len(" ".join(s_words))
        t_norm_len = len(" ".join(t.split()))
        if t_norm_len < max(4, int(s_norm_len * 0.30)):
            return True

    return False


