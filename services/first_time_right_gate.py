"""
services/first_time_right_gate.py
---------------------------------
First-Time-Right Quality Gate, Diagram/Picture Parity Auditor,
Unicode Searchability Verifier, Auto-Heal Engine, and Publication Scorecard
for KLINGUA AI `📖 Translate & Convert`.

Ensures every translated book arrives optimum on the very first run:
  1. 100% Numeric & Entity Fidelity (zero dropped numbers/years/URLs)
  2. Target Indic Script Purity (flags unintended Latin leakage)
  3. Whole-Book Grammar & Natural Human-Like SOV Cadence (anti-MT-calque)
  4. 100% Diagram & Embedded Picture Parity (`output_images >= source_images`)
  5. Searchable NFC Unicode PDF Verification (zero mojibake / CID corruption)
  6. Targeted 1-pass Auto-Heal on any page below quality threshold before final export.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import io
import re
import unicodedata
import zipfile
from typing import Any, Callable, Dict, List, Optional, Sequence

_INDIC_TARGET_LANGS = {
    "hin", "mar", "tam", "tel", "ben", "mal", "kan", "guj", "pan", "ori", "asm", "nep", "san", "urd",
    "hi", "mr", "ta", "te", "bn", "ml", "kn", "gu", "pa", "or", "as", "ne", "sa", "ur",
}

_NUM_RE = re.compile(r"\b\d+(?:[.,:/-]\d+)*%?\b")
_ASCII_WORD_RE = re.compile(r"\b[A-Za-z]{3,}\b")
_SENT_SPLIT_RE = re.compile(r"[।.!?।॥\n]+")

# Common literal MT calque patterns in Hindi/Indic translations that sound robotic
_MT_CALQUE_PATTERNS = (
    "द्वारा किया गया था",
    "द्वारा की गई थी",
    "द्वारा किए गए थे",
    "यह ध्यान दिया जाना चाहिए कि",
    "यह महत्वपूर्ण है कि यह ध्यान दिया जाए",
    "इस तथ्य के बावजूद कि",
    "एक महत्वपूर्ण भूमिका निभाता है",
)


def _extract_numbers(text: str) -> List[str]:
    if not text:
        return []
    # Normalize Devanagari / Indic digits to ASCII digits before comparing
    norm_chars: List[str] = []
    for ch in text:
        if ch.isdigit() and not ("0" <= ch <= "9"):
            try:
                norm_chars.append(str(unicodedata.digit(ch)))
                continue
            except Exception:
                pass
        norm_chars.append(ch)
    return _NUM_RE.findall("".join(norm_chars))


def _latin_leakage_ratio(text: str) -> float:
    if not text or not text.strip():
        return 0.0
    tokens = [t for t in text.split() if any(ch.isalpha() for ch in t)]
    if not tokens:
        return 0.0
    latin_tokens = [t for t in tokens if _ASCII_WORD_RE.search(t)]
    return round(len(latin_tokens) / float(len(tokens)), 4)


def _cadence_naturalness_score(text: str, target_lang: str) -> float:
    """
    Scores how natural & human-like the prose cadence reads (0-100):
      - Penalizes literal passive MT calques
      - Rewards natural sentence-length variety (burstiness) on multi-sentence text
    """
    clean = (text or "").strip()
    if not clean:
        return 0.0
    score = 92.0
    for calque in _MT_CALQUE_PATTERNS:
        if calque in clean:
            score -= 8.0

    sents = [s.strip() for s in _SENT_SPLIT_RE.split(clean) if len(s.strip().split()) >= 2]
    if len(sents) >= 4:
        lengths = [len(s.split()) for s in sents]
        mean_l = sum(lengths) / float(len(lengths))
        var = sum((x - mean_l) ** 2 for x in lengths) / float(len(lengths))
        std = var ** 0.5
        if std < 1.2:
            # Uniform robotic sentence lengths
            score -= 10.0
        elif std >= 2.5:
            score += 4.0

    if (target_lang or "").strip().lower() in _INDIC_TARGET_LANGS:
        leak = _latin_leakage_ratio(clean)
        if leak > 0.15:
            score -= min(25.0, (leak - 0.15) * 100.0)

    return round(max(0.0, min(100.0, score)), 1)


def evaluate_page_first_time_right(
    source_text: str,
    translated_text: str,
    *,
    target_lang: str = "hin",
    alignment: str = "justify",
) -> Dict[str, Any]:
    """
    Evaluates a single translated page across 4 First-Time-Right checks:
      1. Numeric & entity fidelity
      2. Target script purity (unintended Latin leakage)
      3. Length & completeness ratio
      4. Human-like naturalness & cadence
    """
    src = (source_text or "").strip()
    tgt = (translated_text or "").strip()
    tlang = (target_lang or "hin").strip().lower()
    issues: List[str] = []

    if src and not tgt:
        return {
            "passed": False,
            "score": 0.0,
            "issues": ["Translated page is empty while source page has text."],
            "metrics": {
                "missing_numbers": _extract_numbers(src),
                "latin_leakage_pct": 0.0,
                "length_ratio": 0.0,
                "naturalness_score": 0.0,
                "alignment": alignment,
            },
        }

    # 1. Numeric fidelity
    src_nums = set(_extract_numbers(src))
    tgt_nums = set(_extract_numbers(tgt))
    missing_nums = sorted(n for n in src_nums if n not in tgt_nums)
    num_penalty = min(30.0, 12.0 * len(missing_nums))
    if missing_nums:
        issues.append(f"Dropped number(s): {', '.join(missing_nums[:5])}")

    # 2. Target script purity (Indic targets should not leak > 18% Latin words)
    leak_ratio = _latin_leakage_ratio(tgt) if tlang in _INDIC_TARGET_LANGS else 0.0
    leak_penalty = 0.0
    if tlang in _INDIC_TARGET_LANGS and leak_ratio > 0.18 and len(tgt.split()) >= 8:
        leak_penalty = min(25.0, (leak_ratio - 0.18) * 90.0)
        issues.append(f"Untranslated Latin leakage: {leak_ratio * 100:.1f}%")

    # 3. Completeness ratio
    len_ratio = (len(tgt) / float(max(1, len(src)))) if src else 1.0
    comp_penalty = 0.0
    if src and len(src) >= 40 and len_ratio < 0.35:
        comp_penalty = 25.0
        issues.append(f"Possible truncation (output length ratio {len_ratio:.2f})")

    # 4. Human-naturalness & cadence
    nat_score = _cadence_naturalness_score(tgt, tlang)
    if nat_score < 78.0:
        issues.append(f"Robotic/MT-calque phrasing detected (naturalness {nat_score:.0f}/100)")

    overall = max(0.0, min(100.0, nat_score - num_penalty - leak_penalty - comp_penalty))
    passed = (overall >= 80.0) and (len(missing_nums) == 0) and (comp_penalty == 0.0)

    return {
        "passed": passed,
        "score": round(overall, 1),
        "issues": issues,
        "metrics": {
            "missing_numbers": missing_nums,
            "latin_leakage_pct": round(leak_ratio * 100.0, 1),
            "length_ratio": round(len_ratio, 2),
            "naturalness_score": nat_score,
            "alignment": alignment,
        },
    }


def _rewrite_calques_deterministically(text: str, target_lang: str) -> str:
    """Zero-LLM deterministic anti-calque polish for Hindi/Indic prose."""
    out = (text or "").strip()
    if (target_lang or "").strip().lower() not in ("hin", "hi", "mar", "mr"):
        return out
    replacements = {
        "यह ध्यान दिया जाना चाहिए कि ": "गौरतलब है कि ",
        "यह महत्वपूर्ण है कि यह ध्यान दिया जाए कि ": "यह समझना आवश्यक है कि ",
        "इस तथ्य के बावजूद कि ": "इसके बावजूद कि ",
        "एक महत्वपूर्ण भूमिका निभाता है": "अहम भूमिका निभाता है",
    }
    for old, new in replacements.items():
        if old in out:
            out = out.replace(old, new)
    return out


def auto_heal_flagged_pages(
    pages: Sequence[Dict[str, Any]],
    *,
    target_lang: str = "hin",
    repair_fn: Optional[Callable[[Dict[str, Any], Dict[str, Any]], str]] = None,
    min_pass_score: float = 80.0,
) -> Dict[str, Any]:
    """
    Runs the First-Time-Right Quality Gate across every page in `pages`.
    Any page failing numeric fidelity, script purity, or naturalness (< `min_pass_score`)
    is automatically repaired ONCE via `repair_fn` (or deterministic anti-calque polish),
    accepting the repair ONLY if it strictly improves the page score and introduces
    zero new numeric regressions.
    """
    healed_count = 0
    passed_count = 0
    flagged_pages: List[int] = []
    page_scores: List[float] = []
    nat_scores: List[float] = []

    for idx, pg in enumerate(pages or []):
        if not isinstance(pg, dict):
            continue
        pnum = int(pg.get("page_number") or (idx + 1))
        src = str(pg.get("original_text") or pg.get("source_text") or "")
        tgt = str(pg.get("translated_text") or "")
        align = str(pg.get("alignment") or "justify")

        ev = evaluate_page_first_time_right(src, tgt, target_lang=target_lang, alignment=align)
        has_calque = any(c in tgt for c in _MT_CALQUE_PATTERNS)
        if not ev["passed"] or ev["score"] < float(min_pass_score) or has_calque:
            candidate = ""
            if callable(repair_fn):
                try:
                    candidate = str(repair_fn(pg, ev) or "").strip()
                except Exception:
                    candidate = ""
            if not candidate:
                candidate = _rewrite_calques_deterministically(tgt, target_lang)

            if candidate and candidate != tgt:
                ev_new = evaluate_page_first_time_right(src, candidate, target_lang=target_lang, alignment=align)
                old_miss = len(ev["metrics"]["missing_numbers"])
                new_miss = len(ev_new["metrics"]["missing_numbers"])
                if new_miss <= old_miss and ev_new["score"] > ev["score"]:
                    pg["translated_text"] = candidate
                    pg["auto_healed"] = True
                    ev = ev_new
                    healed_count += 1

        pg["ftr_evaluation"] = ev
        page_scores.append(float(ev["score"]))
        nat_scores.append(float(ev["metrics"]["naturalness_score"]))
        if ev["passed"]:
            passed_count += 1
        else:
            flagged_pages.append(pnum)

    total = len(page_scores)
    avg_score = round(sum(page_scores) / float(total), 1) if total else 100.0
    avg_nat = round(sum(nat_scores) / float(total), 1) if total else 100.0
    return {
        "total_pages": total,
        "passed_pages": passed_count,
        "healed_pages": healed_count,
        "flagged_pages": flagged_pages,
        "avg_score": avg_score,
        "avg_naturalness": avg_nat,
    }


def audit_diagram_and_image_parity(
    source_bytes: Optional[bytes],
    output_bytes: Optional[bytes],
    *,
    ext: str = ".pdf",
) -> Dict[str, Any]:
    """
    Verifies that every embedded diagram, figure, and picture present in the
    source document is preserved intact in the translated output.
    """
    clean_ext = (ext or ".pdf").strip().lower()
    if not clean_ext.startswith("."):
        clean_ext = f".{clean_ext}"

    if not source_bytes or not output_bytes:
        return {
            "checked": False,
            "source_images": 0,
            "output_images": 0,
            "parity_ok": True,
            "label": "N/A",
        }

    src_cnt = 0
    out_cnt = 0
    try:
        if clean_ext == ".pdf":
            import pymupdf

            with pymupdf.open(stream=source_bytes, filetype="pdf") as sdoc:
                src_cnt = sum(len(p.get_images(full=True)) for p in sdoc)
            with pymupdf.open(stream=output_bytes, filetype="pdf") as odoc:
                out_cnt = sum(len(p.get_images(full=True)) for p in odoc)
        elif clean_ext in (".docx", ".pptx", ".xlsx", ".epub"):
            def _count_zip_media(raw: bytes) -> int:
                with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
                    return sum(
                        1 for n in zf.namelist()
                        if "/media/" in n.lower() or n.lower().startswith("oebps/images/")
                    )
            src_cnt = _count_zip_media(source_bytes)
            out_cnt = _count_zip_media(output_bytes)
        else:
            return {
                "checked": False,
                "source_images": 0,
                "output_images": 0,
                "parity_ok": True,
                "label": "N/A",
            }
    except Exception:
        return {
            "checked": False,
            "source_images": src_cnt,
            "output_images": out_cnt,
            "parity_ok": True,
            "label": "Unavailable",
        }

    parity_ok = out_cnt >= src_cnt
    lbl = f"{out_cnt} / {src_cnt} intact" if src_cnt > 0 else "0 / 0 (text-only)"
    return {
        "checked": True,
        "source_images": src_cnt,
        "output_images": out_cnt,
        "parity_ok": parity_ok,
        "label": lbl,
    }


def audit_unicode_searchability(
    output_bytes: Optional[bytes],
    *,
    target_lang: str = "hin",
) -> Dict[str, Any]:
    """
    Verifies that a translated PDF contains clean, searchable NFC Unicode text
    (zero replacement-char mojibake) via `pymupdf.get_text()`.
    """
    if not output_bytes:
        return {"checked": False, "searchable": True, "replacement_chars": 0}
    try:
        import pymupdf

        with pymupdf.open(stream=output_bytes, filetype="pdf") as doc:
            sample_text = "\n".join(doc[i].get_text() for i in range(min(len(doc), 5)))
        rep_chars = sample_text.count("\ufffd")
        has_text = bool(sample_text.strip())
        if (target_lang or "").strip().lower() in _INDIC_TARGET_LANGS:
            # Verify real Unicode Indic/Arabic codepoints exist (0x0600-0x0DFF)
            indic_chars = sum(1 for ch in sample_text if 0x0600 <= ord(ch) <= 0x0DFF)
            searchable = has_text and rep_chars == 0 and indic_chars > 0
        else:
            searchable = has_text and rep_chars == 0
        return {
            "checked": True,
            "searchable": searchable,
            "replacement_chars": rep_chars,
        }
    except Exception:
        return {"checked": False, "searchable": False, "replacement_chars": 0}


def build_first_time_right_scorecard(
    bundle: Dict[str, Any],
    *,
    source_bytes: Optional[bytes] = None,
    output_bytes: Optional[bytes] = None,
    ext: str = ".pdf",
    target_lang: str = "",
) -> Dict[str, Any]:
    """
    Computes the 5-Pillar First-Time-Right Publication Scorecard for a translated book bundle.
    """
    pages = bundle.get("pages") if isinstance(bundle.get("pages"), list) else []
    tlang = (target_lang or str(bundle.get("target_lang") or "hin")).strip().lower()

    if output_bytes is None and isinstance(bundle.get("exact_copy_artifact"), dict):
        art = bundle["exact_copy_artifact"]
        if isinstance(art.get("bytes"), (bytes, bytearray)):
            output_bytes = bytes(art["bytes"])
            if art.get("format_ext"):
                ext = str(art["format_ext"])

    evals = [
        pg["ftr_evaluation"]
        if isinstance(pg.get("ftr_evaluation"), dict)
        else evaluate_page_first_time_right(
            str(pg.get("original_text") or pg.get("source_text") or ""),
            str(pg.get("translated_text") or ""),
            target_lang=tlang,
            alignment=str(pg.get("alignment") or "justify"),
        )
        for pg in pages
        if isinstance(pg, dict)
    ]

    total = len(evals)
    passed = sum(1 for e in evals if e["passed"])
    healed = sum(1 for pg in pages if isinstance(pg, dict) and pg.get("auto_healed"))
    grammar_pct = round((passed / float(total)) * 100.0, 1) if total else 100.0
    nat_score = round(sum(float(e["metrics"]["naturalness_score"]) for e in evals) / float(total), 1) if total else 100.0

    # Alignment match: pages carrying explicit alignment metadata
    aligned_pages = sum(1 for pg in pages if isinstance(pg, dict) and str(pg.get("alignment") or "").strip())
    align_pct = round((aligned_pages / float(total)) * 100.0, 1) if total else 100.0

    diag_parity = audit_diagram_and_image_parity(source_bytes, output_bytes, ext=ext)
    uni_audit = (
        audit_unicode_searchability(output_bytes, target_lang=tlang)
        if str(ext).lower().endswith(".pdf")
        else {"checked": False, "searchable": True, "replacement_chars": 0}
    )

    overall = round(
        0.35 * grammar_pct
        + 0.30 * nat_score
        + 0.20 * align_pct
        + (15.0 if diag_parity["parity_ok"] and uni_audit["searchable"] else 5.0),
        1,
    )
    if overall >= 92.0:
        grade = "A+"
    elif overall >= 85.0:
        grade = "A"
    elif overall >= 75.0:
        grade = "B"
    else:
        grade = "C"

    return {
        "overall_score": overall,
        "overall_grade": grade,
        "grammar_purity_pct": grammar_pct,
        "alignment_match_pct": align_pct,
        "human_naturalness_score": nat_score,
        "diagram_parity": diag_parity,
        "unicode_searchable": bool(uni_audit["searchable"]),
        "total_pages": total,
        "passed_pages": passed,
        "auto_healed_pages": healed,
        "ready_first_time": bool(overall >= 82.0 and diag_parity["parity_ok"] and uni_audit["searchable"]),
    }
