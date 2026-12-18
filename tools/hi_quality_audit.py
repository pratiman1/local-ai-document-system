#!/usr/bin/env python3
"""
tools/hi_quality_audit.py
-------------------------
Quantitative quality audit comparing an English source PDF against its Hindi
translated PDF output.

Measures per page & document-wide:
  1. English word count, Hindi (Devanagari + protected tokens) word count, and ratio
  2. Trailing ellipsis count (`...` or `…` ending a line or sentence — truncation marker)
  3. Leftover Latin words inside Devanagari lines (excluding scientific protected terms)
  4. Letter-by-letter transliterated acronyms / inner dandas (e.g. `ए। टी। पी।`, `डी। एन। ए।`)
  5. Digit-sequence preservation (every digit sequence in English appears in Hindi on same page)
  6. Glued joins (`clay.These`, `word.Word` missing space after punctuation)
  7. Detached bullets (`•` alone on a line)

Usage:
    python tools/hi_quality_audit.py source_en.pdf output_hi.pdf
    python tools/hi_quality_audit.py source_en.pdf output_hi.pdf --pages 6,40,44,118,180,201
    python tools/hi_quality_audit.py source_en.pdf output_hi.pdf --json baseline.json
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import pymupdf

# Protected scientific/biological/chemical terms allowed in Latin script inside Hindi text
PROTECTED_EXACT_TERMS: Set[str] = {
    "DNA", "RNA", "mRNA", "miRNA", "tRNA", "rRNA", "siRNA", "snRNA", "ncRNA", "cDNA", "gDNA", "mtDNA",
    "ATP", "ADP", "AMP", "GTP", "GDP", "GMP", "CTP", "UTP", "dNTP", "dATP", "dGTP", "dCTP", "dTTP",
    "NAD", "NADH", "NADP", "NADPH", "FAD", "FADH2", "CoA",
    "PCR", "RT-PCR", "qPCR", "UTR", "ORF", "SNP", "STR", "RFLP", "AFLP", "CRISPR", "Cas9",
    "HGNC", "NCBI", "BLAST", "OMIM", "GO", "KEGG", "PDB", "EMBL", "ENCODE",
    "UV", "IR", "NMR", "X-ray", "pH", "pKa", "Tm", "Km", "Vmax", "kDa", "Da", "bp", "kb", "Mb", "Gb", "nt",
    "mM", "uM", "μM", "nM", "pM", "mg", "ug", "μg", "ng", "pg", "mL", "uL", "μL", "L", "mol", "mmol",
    "Fig", "Figs", "Table", "Eq", "Ref", "Vol", "No", "pp", "et", "al", "etc", "e.g", "i.e", "vs", "ca",
    "NaOH", "HCl", "NaCl", "KCl", "MgCl2", "CaCl2", "H2O", "CO2", "O2", "N2", "NH3", "H2SO4", "CH4",
    "EDTA", "SDS", "PAGE", "Tris", "HEPES", "PBS", "DMSO", "BSA", "DTT", "PMSF", "IPTG", "X-gal",
    "GFP", "YFP", "CFP", "RFP", "RFP", "EGFP", "RFP", "DAPI", "FITC", "Cy3", "Cy5",
    "MHC", "HLA", "IgG", "IgM", "IgA", "IgE", "ELISA", "FACS", "ChIP", "RNAi", "FISH", "CGH",
    "GWAS", "QTL", "LOD", "cM", "LD", "HWE", "FST", "Ne",
    "E. coli", "S. cerevisiae", "D. melanogaster", "C. elegans", "A. thaliana", "M. musculus", "H. sapiens",
    "coli", "cerevisiae", "melanogaster", "elegans", "thaliana", "musculus", "sapiens",
    "subtilis", "pneumoniae", "aureus", "typhimurium", "pombe", "Escherichia", "Saccharomyces",
    "Drosophila", "Caenorhabditis", "Arabidopsis", "Bacillus", "Streptococcus", "Salmonella",
    "dC", "tC", "tCO", "tCnitro", "Affymetrix",
}

_PROTECTED_UPPER: Set[str] = {t.upper() for t in PROTECTED_EXACT_TERMS}

# Patterns for protected scientific identifiers (chemical labels, gene/protein codes, units, Roman numerals)
_PROTECTED_TOKEN_PATTERNS: Tuple[re.Pattern[str], ...] = (
    # Chemical/base analogue labels like 2-AP, 3-MI, 6-MI, 6-MAP, pyrrolo-dC, 5-BrdU, dAMP
    re.compile(r"^(?:\d+[A-Za-z\-]*-[A-Za-z0-9]+|[a-z]+-d[ACGTU]|d[ACGTU]MP|d[ACGTU]TP)$"),
    # Chemical formulas with digits or mixed element caps like NaOH, MgCl2, C6H12O6, H2O
    re.compile(r"^(?:[A-Z][a-z]?\d*){2,}$"),
    # Gene/protein names with digits or mixed case like p53, BRCA1, HoxA1, RecA, LacZ, EcoRI, TaqI, Cas9
    re.compile(r"^(?:[A-Za-z]{1,6}\d+[A-Za-z0-9\-]*|[A-Z][a-z]{1,4}[A-Z][A-Za-z0-9]*)$"),
    # Pure all-caps acronyms (2-6 letters) like DNA, ATP, PCR, UTR, HGNC, CDK, MAPK
    re.compile(r"^[A-Z]{2,6}s?$"),
    # Roman numerals (I, II, III, IV, V, VI, VII, VIII, IX, X, XI, XII)
    re.compile(r"^[IVXLCDM]{1,6}$"),
    # URLs / emails / ISBNs / DOIs
    re.compile(r"^(?:https?://|www\.|doi:|10\.\d{4,}/)", re.IGNORECASE),
    re.compile(r"^[\w.\-+]+@[\w.\-]+\.[A-Za-z]{2,}$"),
)

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_LATIN_WORD_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9\-']*\.?")
_EN_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['\-][A-Za-z0-9]+)*")
_HI_WORD_RE = re.compile(r"[\u0900-\u097F]+|[A-Za-z0-9]+(?:[\-.][A-Za-z0-9]+)*")
_DIGIT_SEQ_RE = re.compile(r"\d+(?:[.,\-/]\d+)*%?")
_TRAILING_ELLIPSIS_RE = re.compile(r"(?:\.\.\.|…)\s*$")
# Item 4: Letter-by-letter transliterated acronyms with dandas OR periods in any mix (`ए। टी। पी।`, `3-एम। आई.`, `एम.आर.एनए`)
_ACRONYM_DANDA_RE = re.compile(r"(?:[\u0900-\u097F]{1,3}[।.]\s*){2,}")
# Glued sentence joins like `clay.These` or `water.However`
_GLUED_JOIN_RE = re.compile(r"[A-Za-z\u0900-\u097F]{2,}[.!?।][A-Za-z\u0900-\u097F]{2,}")
# Extra 2: Latin<->Devanagari glued joins like `DNAनुकसान` or `कोशिकाDNA`
_GLUED_LATIN_DEV_RE = re.compile(r"(?:[A-Za-z][\u0900-\u097F]|[\u0900-\u097F][A-Za-z])")
# Extra 3 + Item 4: Standalone Devanagari acronym spellings AND transliterated base-analogue labels
_DEV_ACRONYM_RE = re.compile(
    r"(?<![\u0900-\u097F])(?:एमटीडीएनए|एमआरएनए|टीआरएनए|आरआरएनए|सीडीएनए|डीएनए|आरएनए|एटीपी|एडीपी|जीटीपी|पीसीआर"
    r"|3-एम[।.]?\s*आई|6-मी|6-एमएपी|पायर?रोलो-?(?:डीसी|dC)|एफिमेट्रिक्स)(?![\u0900-\u097F])"
)
# Extra 1 + Item 6: Glossary consistency checks (source English term -> ALL candidate Hindi spelling variants)
_GLOSSARY_CONSISTENCY_GROUPS: Dict[str, Tuple[str, ...]] = {
    "senescence": ("सेनेसेंस", "सेनसेन्स", "सेनेसेन्स", "संवेदना", "संवेदन", "वृद्धावस्था"),
    "quiescence": ("क्वाइएसेंस", "क्वाइसेंस", "शांति", "शांतता"),
    "damage": ("क्षति", "नुकसान", "हानि"),
    "mutation": ("उत्परिवर्तन",),
    "induction": ("प्रेरण", "शामिल करना"),
}
# Placeholder-corruption detector: catches leaked/mangled placeholder fragments (ID1>, IT1., IG4., ⟦, ⟧, stray #)
_PLACEHOLDER_CORRUPT_RE = re.compile(
    r"[⟦⟧]|(?:\b(?:ID|IT|IG)\d+[>.]?)|(?:#[0-9]{2,}#?)|(?:[>\u0900-\u097FA-Za-z]#|#[\u0900-\u097FA-Za-z])"
)
# Protected terms whose exact per-page occurrence counts in EN must match HI
_COUNT_CHECKED_TERMS: Tuple[str, ...] = (
    "DNA", "mtDNA", "3-MI", "6-MI", "6-MAP", "2-AP", "ATP", "tC", "tCO", "FRET",
)
# Detached bullet alone on a line
_DETACHED_BULLET_RE = re.compile(r"^\s*[•●▪◦■◆–—\-]\s*$")


def is_protected_latin_token(token: str) -> bool:
    """Returns True if `token` is a legitimate protected scientific/technical Latin token."""
    # Fix 3: Strip trailing hyphen (e.g. `RNA-` from `RNA-dependent` / `RNA-निर्भर`) without weakening other checks
    clean = token.strip(".,;:!?()[]{}\"'`’“”-")
    if not clean or len(clean) <= 1:
        return True
    if clean in PROTECTED_EXACT_TERMS or clean.upper() in _PROTECTED_UPPER:
        return True
    # Also treat protected-term + hyphen + Hindi/Latin suffix where prefix is protected
    if "-" in clean:
        head = clean.split("-", 1)[0]
        if head in PROTECTED_EXACT_TERMS or head.upper() in _PROTECTED_UPPER:
            return True
    for pat in _PROTECTED_TOKEN_PATTERNS:
        if pat.match(clean):
            return True
    return False


def _normalize_digits(s: str) -> str:
    """Converts Devanagari digits ०-९ to ASCII 0-9 for numeric comparison."""
    trans = str.maketrans("०१२३४५६७८९", "0123456789")
    return (s or "").translate(trans)


def audit_page_texts(en_text: str, hi_text: str, page_number: int) -> Dict[str, Any]:
    """Computes all Step-0 quality metrics for a single page pair."""
    en_clean = (en_text or "").strip()
    hi_clean = (hi_text or "").strip()

    en_words = _EN_WORD_RE.findall(en_clean)
    hi_words = _HI_WORD_RE.findall(hi_clean)
    en_wc = len(en_words)
    hi_wc = len(hi_words)
    ratio = round(hi_wc / en_wc, 3) if en_wc > 0 else (1.0 if hi_wc == 0 else 1.0)

    hi_lines = [ln.strip() for ln in hi_clean.splitlines() if ln.strip()]

    # Trailing ellipses (per line / sentence)
    trailing_ellipses = sum(1 for ln in hi_lines if _TRAILING_ELLIPSIS_RE.search(ln))
    # Also count mid-line sentence-ending ellipses like "गया... अगला"
    trailing_ellipses += len(re.findall(r"[\u0900-\u097FA-Za-z](?:\.\.\.|…)(?=\s+[A-Za-z\u0900-\u097F])", hi_clean))

    # Leftover unprotected Latin words inside Devanagari lines
    leftover_latin: List[str] = []
    for ln in hi_lines:
        if not _DEVANAGARI_RE.search(ln):
            # Pure-English line on a Hindi page: count all unprotected Latin words if >= 3 words
            toks = _LATIN_WORD_RE.findall(ln)
            unprot = [t.strip(".") for t in toks if not is_protected_latin_token(t)]
            if len(unprot) >= 3:
                leftover_latin.extend(unprot)
            continue
        for tok in _LATIN_WORD_RE.findall(ln):
            if not is_protected_latin_token(tok):
                leftover_latin.append(tok.strip("."))

    # Acronym inner-danda patterns (e.g. `ए। टी। पी।`, `डी। एन। ए।`)
    acronym_danda_hits = _ACRONYM_DANDA_RE.findall(hi_clean)

    # Glued joins (e.g. `clay.These`) + Latin<->Devanagari glued joins (`DNAनुकसान`)
    glued_joins = _GLUED_JOIN_RE.findall(hi_clean)
    glued_latin_dev = _GLUED_LATIN_DEV_RE.findall(hi_clean)

    # Extra 3: Devanagari acronym spellings (`डीएनए`, `आरएनए`, `एटीपी`, `एमआरएनए`, `एमटीडीएनए`)
    dev_acronyms = _DEV_ACRONYM_RE.findall(hi_clean)

    # Extra 1: Glossary rendering consistency per page
    glossary_variants: Dict[str, List[str]] = {}
    for g_en, variants in _GLOSSARY_CONSISTENCY_GROUPS.items():
        if re.search(rf"\b{re.escape(g_en)}\b", en_clean, re.IGNORECASE):
            found_v = [v for v in variants if re.search(rf"(?<![\u0900-\u097F]){re.escape(v)}(?![\u0900-\u097F])", hi_clean)]
            if found_v:
                glossary_variants[g_en] = found_v

    # Placeholder corruption fragments (ID1>, IT1., IG4., ⟦, ⟧, stray #)
    placeholder_corrupt = _PLACEHOLDER_CORRUPT_RE.findall(hi_clean)

    # Exact per-page protected term count parity (EN vs HI)
    term_count_mismatches: List[Dict[str, Any]] = []
    for _cterm in _COUNT_CHECKED_TERMS:
        # Allow hyphens next to FRET (e.g. FRET-donor / FRET-acceptor) in both EN and HI
        if _cterm == "FRET":
            _cpat = re.compile(r"(?<![A-Za-z0-9])FRET(?![A-Za-z0-9])")
        else:
            _cpat = re.compile(rf"(?<![A-Za-z0-9\-]){re.escape(_cterm)}(?![A-Za-z0-9\-])")
        _en_for_c = re.sub(r"\bDNAchips\b", "DNA chips", en_clean) if _cterm == "DNA" else en_clean
        _en_c = len(_cpat.findall(_en_for_c))
        _hi_c = len(_cpat.findall(hi_clean))
        if _en_c != _hi_c:
            term_count_mismatches.append({"term": _cterm, "en": _en_c, "hi": _hi_c})

    # Parenthesis balance check: count "(" and ")" in EN and HI per page
    en_open_p, en_close_p = en_clean.count("("), en_clean.count(")")
    hi_open_p, hi_close_p = hi_clean.count("("), hi_clean.count(")")
    parens_balanced = (hi_open_p == hi_close_p) and (en_open_p != en_close_p or hi_open_p == en_open_p)

    # Detached bullets
    detached_bullets = sum(1 for ln in hi_lines if _DETACHED_BULLET_RE.match(ln))

    # Digit sequence preservation
    en_digits = sorted(set(_DIGIT_SEQ_RE.findall(en_clean)))
    hi_norm = _normalize_digits(hi_clean)
    hi_digits_set = set(_DIGIT_SEQ_RE.findall(hi_norm))
    missing_digits = [d for d in en_digits if d not in hi_digits_set and d not in hi_norm]

    return {
        "page": page_number,
        "en_words": en_wc,
        "hi_words": hi_wc,
        "ratio": ratio,
        "trailing_ellipses": trailing_ellipses,
        "leftover_latin_count": len(leftover_latin),
        "leftover_latin_sample": leftover_latin[:8],
        "acronym_danda_count": len(acronym_danda_hits),
        "acronym_danda_sample": [h.strip() for h in acronym_danda_hits[:5]],
        "glued_joins_count": len(glued_joins),
        "glued_latin_dev_count": len(glued_latin_dev),
        "dev_acronym_count": len(dev_acronyms),
        "dev_acronym_sample": dev_acronyms[:6],
        "placeholder_corrupt_count": len(placeholder_corrupt),
        "placeholder_corrupt_sample": placeholder_corrupt[:6],
        "term_count_mismatches": term_count_mismatches,
        "en_parens": [en_open_p, en_close_p],
        "hi_parens": [hi_open_p, hi_close_p],
        "parens_balanced": parens_balanced,
        "glossary_variants": glossary_variants,
        "detached_bullets": detached_bullets,
        "en_digit_count": len(en_digits),
        "missing_digits_count": len(missing_digits),
        "missing_digits": missing_digits[:10],
        "all_digits_preserved": len(missing_digits) == 0,
    }


def audit_pdfs(
    en_pdf_path: str | Path,
    hi_pdf_path: str | Path,
    *,
    only_pages: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Audits an English source PDF against a Hindi translated PDF."""
    en_doc = pymupdf.open(str(en_pdf_path))
    hi_doc = pymupdf.open(str(hi_pdf_path))
    try:
        total_pages = max(len(en_doc), len(hi_doc))
        target_set = set(only_pages) if only_pages else None
        rows: List[Dict[str, Any]] = []
        for pno in range(1, total_pages + 1):
            if target_set is not None and pno not in target_set:
                continue
            en_txt = en_doc[pno - 1].get_text("text") if pno <= len(en_doc) else ""
            hi_txt = hi_doc[pno - 1].get_text("text") if pno <= len(hi_doc) else ""
            rows.append(audit_page_texts(en_txt, hi_txt, pno))
    finally:
        en_doc.close()
        hi_doc.close()

    non_empty_ratios = [r["ratio"] for r in rows if r["en_words"] >= 20]
    median_ratio = round(statistics.median(non_empty_ratios), 3) if non_empty_ratios else 1.0
    min_ratio = round(min(non_empty_ratios), 3) if non_empty_ratios else 1.0
    under_60_pages = [r["page"] for r in rows if r["en_words"] >= 40 and r["ratio"] < 0.60]
    total_ellipses = sum(r["trailing_ellipses"] for r in rows)
    total_leftover_latin = sum(r["leftover_latin_count"] for r in rows)
    total_acronym_dandas = sum(r["acronym_danda_count"] for r in rows)
    total_glued = sum(r["glued_joins_count"] for r in rows)
    total_glued_latin_dev = sum(r["glued_latin_dev_count"] for r in rows)
    total_dev_acronyms = sum(r["dev_acronym_count"] for r in rows)
    total_placeholder_corrupt = sum(r["placeholder_corrupt_count"] for r in rows)
    pages_term_mismatches = [
        {"page": r["page"], "mismatches": r["term_count_mismatches"]}
        for r in rows
        if r["term_count_mismatches"]
    ]
    pages_paren_mismatch = [
        {"page": r["page"], "en": r["en_parens"], "hi": r["hi_parens"]}
        for r in rows
        if not r["parens_balanced"]
    ]
    total_detached_bullets = sum(r["detached_bullets"] for r in rows)
    pages_missing_digits = [r["page"] for r in rows if not r["all_digits_preserved"]]

    # Aggregate document-wide glossary consistency
    doc_gloss: Dict[str, Set[str]] = {}
    for r in rows:
        for k_g, vals in (r.get("glossary_variants") or {}).items():
            doc_gloss.setdefault(k_g, set()).update(vals)
    inconsistent_glossary = {k_g: sorted(vs) for k_g, vs in doc_gloss.items() if len(vs) > 1}

    targets = {
        "median_ratio_ge_0_90": median_ratio >= 0.90,
        "no_page_under_0_60": len(under_60_pages) == 0,
        "zero_trailing_ellipses": total_ellipses == 0,
        "zero_acronym_dandas": total_acronym_dandas == 0,
        "zero_leftover_latin": total_leftover_latin == 0,
        "all_digits_preserved": len(pages_missing_digits) == 0,
        "zero_detached_bullets": total_detached_bullets == 0,
        "zero_glued_joins": (total_glued + total_glued_latin_dev) == 0,
        "zero_dev_acronyms": total_dev_acronyms == 0,
        "zero_placeholder_corruption": total_placeholder_corrupt == 0,
        "protected_term_counts_match": len(pages_term_mismatches) == 0,
        "parens_balanced": len(pages_paren_mismatch) == 0,
        "glossary_consistent": len(inconsistent_glossary) == 0,
    }
    return {
        "source_pdf": str(en_pdf_path),
        "hindi_pdf": str(hi_pdf_path),
        "audited_pages": len(rows),
        "summary": {
            "median_ratio": median_ratio,
            "min_ratio": min_ratio,
            "pages_under_0_60": under_60_pages,
            "total_trailing_ellipses": total_ellipses,
            "total_leftover_latin": total_leftover_latin,
            "total_acronym_dandas": total_acronym_dandas,
            "total_glued_joins": total_glued,
            "total_glued_latin_dev": total_glued_latin_dev,
            "total_dev_acronyms": total_dev_acronyms,
            "total_placeholder_corrupt": total_placeholder_corrupt,
            "pages_term_mismatches": pages_term_mismatches,
            "pages_paren_mismatch": pages_paren_mismatch,
            "inconsistent_glossary": inconsistent_glossary,
            "total_detached_bullets": total_detached_bullets,
            "pages_missing_digits": pages_missing_digits,
            "targets": targets,
            "all_targets_passed": all(targets.values()),
        },
        "pages": rows,
    }


def _print_table(report: Dict[str, Any]) -> None:
    hdr = f"{'Page':>4} | {'EN_W':>5} | {'HI_W':>5} | {'Ratio':>5} | {'Ellip':>5} | {'Latin':>5} | {'Acr।':>4} | {'Glued':>5} | {'GLatD':>5} | {'DevAc':>5} | {'PhErr':>5} | {'TrmMis':>6} | {'Bull':>4} | {'DigitsOK':>8}"
    print(hdr)
    print("-" * len(hdr))
    for r in report["pages"]:
        print(
            f"{r['page']:>4} | {r['en_words']:>5} | {r['hi_words']:>5} | {r['ratio']:>5.2f} | "
            f"{r['trailing_ellipses']:>5} | {r['leftover_latin_count']:>5} | {r['acronym_danda_count']:>4} | "
            f"{r['glued_joins_count']:>5} | {r['glued_latin_dev_count']:>5} | {r['dev_acronym_count']:>5} | "
            f"{r['placeholder_corrupt_count']:>5} | {len(r['term_count_mismatches']):>6} | "
            f"{r['detached_bullets']:>4} | {'YES' if r['all_digits_preserved'] else 'NO':>8}"
        )
    s = report["summary"]
    print("\n=== SUMMARY ===")
    print(f"Audited pages          : {report['audited_pages']}")
    print(f"Median HI/EN word ratio: {s['median_ratio']:.3f}  (min={s['min_ratio']:.3f}, target >= 0.90)")
    print(f"Pages < 0.60 ratio     : {len(s['pages_under_0_60'])}  {s['pages_under_0_60'][:15]}")
    print(f"Trailing ellipses      : {s['total_trailing_ellipses']}  (target == 0)")
    print(f"Leftover Latin words   : {s['total_leftover_latin']}  (target == 0)")
    print(f"Acronym inner dandas   : {s['total_acronym_dandas']}  (target == 0)")
    print(f"Glued joins (punct)    : {s['total_glued_joins']}  (target == 0)")
    print(f"Glued joins (Lat<->Dev): {s['total_glued_latin_dev']}  (target == 0)")
    print(f"Devanagari acronyms    : {s['total_dev_acronyms']}  (target == 0)")
    print(f"Placeholder corruption : {s['total_placeholder_corrupt']}  (target == 0)")
    print(f"Term count mismatches  : {len(s['pages_term_mismatches'])}  {s['pages_term_mismatches'][:5]}")
    print(f"Paren balance mismatch : {len(s['pages_paren_mismatch'])}  {s['pages_paren_mismatch'][:5]}")
    print(f"Glossary drift terms   : {len(s['inconsistent_glossary'])}  {s['inconsistent_glossary']}")
    print(f"Detached bullets       : {s['total_detached_bullets']}  (target == 0)")
    print(f"Pages missing digits   : {len(s['pages_missing_digits'])}  {s['pages_missing_digits'][:15]}")
    print(f"ALL TARGETS PASSED     : {'YES' if s['all_targets_passed'] else 'NO'}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Audit English->Hindi translated PDF quality.")
    ap.add_argument("source_en_pdf", help="Path to original English PDF")
    ap.add_argument("output_hi_pdf", help="Path to translated Hindi PDF")
    ap.add_argument("--pages", default="", help="Comma-separated 1-based page numbers (e.g. 6,40,44,118,180,201)")
    ap.add_argument("--json", dest="json_out", default="", help="Optional path to save full JSON audit report")
    args = ap.parse_args(argv)

    only_pages = [int(x.strip()) for x in args.pages.split(",") if x.strip().isdigit()] if args.pages else None
    report = audit_pdfs(args.source_en_pdf, args.output_hi_pdf, only_pages=only_pages)
    _print_table(report)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report -> {args.json_out}")
    return 0 if report["summary"]["all_targets_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
