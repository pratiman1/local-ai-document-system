"""G7 (Bible consistency & honorifics), G9 (TOC structure), G11 (Engineering), and A1 (Advisory)."""

from __future__ import annotations

import re
import subprocess
import sys
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import pymupdf

from . import config
from .languages import ascii_digits, gate_language

_NUKTA_STRIP = str.maketrans({
    "\u0958": "क",
    "\u0959": "ख",
    "\u095a": "ग",
    "\u095b": "ज",
    "\u095c": "ड",
    "\u095d": "ढ",
    "\u095e": "फ",
    "\u093c": "",
})
_INFORMAL_BIO_PRONOUNS = re.compile(r"(?<![\u0900-\u097F])(उसने|उसको)(?![\u0900-\u097F])")
_QUOTE_SPANS = re.compile(r"[\"\u201c\u2018'][^\"\u201d\u2019']{1,240}[\"\u201d\u2019']")


def _auto_orthographic_variants(canonical: str) -> Set[str]:
    """Generates deterministic CHD-2024 orthographic drift candidates (ए/ऐ, ऑ/ओ, nukta, ट्ज़/त्ज़)."""
    c = unicodedata.normalize("NFC", canonical).strip()
    if not c or not re.search(r"[\u0900-\u097F]", c):
        return set()
    cands: Set[str] = set()
    no_nukta = unicodedata.normalize("NFC", c.translate(_NUKTA_STRIP))
    if no_nukta != c:
        cands.add(no_nukta)
    swaps = [
        ("ए", "ऐ"),
        ("ऐ", "ए"),
        ("ऑ", "ओ"),
        ("ऑ", "अ"),
        ("ॉ", "ो"),
        ("ॉ", ""),
        ("ट्ज़", "त्ज़"),
        ("त्ज़", "ट्ज़"),
        ("फ़ो", "फ़"),
        ("फो", "फ"),
    ]
    seeds = {c, no_nukta}
    for s in list(seeds):
        for a, b in swaps:
            if a in s:
                v = unicodedata.normalize("NFC", s.replace(a, b, 1))
                if v and v != c and len(v) >= 2:
                    cands.add(v)
    cands.discard(c)
    return cands


def _count_term(text: str, term: str) -> int:
    t = unicodedata.normalize("NFC", term).strip()
    if not t:
        return 0
    if re.search(r"[A-Za-z]", t):
        pat = re.compile(rf"(?<![A-Za-z]){re.escape(t)}(?![A-Za-z])")
    else:
        # Not part of a longer word: no letter or vowel sign right before or after it.
        return sum(
            not any(n and unicodedata.category(n)[0] in "LM" for n in (text[m.start() - 1 : m.start()], text[m.end() : m.end() + 1]))
            for m in re.finditer(re.escape(t), text)
        )
    return len(pat.findall(text))


def g7_consistency(
    source_text: str, target_text: str, bible: Optional[Dict[str, Any]], target_lang: str = "hin"
) -> Dict[str, Any]:
    if not bible:
        return {
            "id": "G7",
            "name": "Consistency",
            "status": "PENDING",
            "value": None,
            "threshold": config.THRESHOLDS["G7"],
            "details": {"reason": "no --bible supplied"},
        }
    src_nfc = unicodedata.normalize("NFC", source_text)
    tgt_nfc = unicodedata.normalize("NFC", target_text)
    entries = bible.get("entries") or []

    active = 0
    consistent = 0
    drifted: List[Dict[str, Any]] = []
    missing: List[Dict[str, Any]] = []

    for ent in entries:
        src_term = str(ent.get("source") or "").strip()
        canon = unicodedata.normalize("NFC", str(ent.get("canonical") or "").strip())
        if not src_term or not canon:
            continue
        if not re.search(rf"(?<![A-Za-z]){re.escape(src_term)}s?(?![A-Za-z])", src_nfc, re.I):
            continue
        active += 1
        canon_cnt = _count_term(tgt_nfc, canon)
        variants = set(ent.get("known_variants") or []) | _auto_orthographic_variants(canon)
        variants.discard(canon)
        var_hits = {}
        for v in sorted(variants):
            vc = _count_term(tgt_nfc, v)
            if vc > 0:
                var_hits[v] = vc
        if canon_cnt >= 1 and not var_hits:
            consistent += 1
        elif var_hits:
            drifted.append({
                "source": src_term,
                "canonical": canon,
                "canonical_count": canon_cnt,
                "variants": var_hits,
            })
        else:
            missing.append({"source": src_term, "canonical": canon})

    honorific_hits: List[str] = []
    lang = gate_language(target_lang)
    if bible.get("biographical_honorifics", False) and lang is not None and lang.informal_pronouns:
        unquoted = _QUOTE_SPANS.sub(" ", tgt_nfc)
        for m in _INFORMAL_BIO_PRONOUNS.finditer(unquoted):
            lo = max(0, m.start() - 25)
            hi = min(len(unquoted), m.end() + 35)
            honorific_hits.append(" ".join(unquoted[lo:hi].split()))

    entry_ratio = (consistent / active) if active else 1.0
    ok = (entry_ratio >= 1.0) and (len(honorific_hits) == 0)
    effective_val = round(entry_ratio if not honorific_hits else min(entry_ratio, 0.99), 4)
    return {
        "id": "G7",
        "name": "Consistency",
        "status": "PASS" if ok else "FAIL",
        "value": effective_val,
        "threshold": config.THRESHOLDS["G7"],
        "details": {
            "bible_status": bible.get("status", "unknown"),
            "active_entries": active,
            "consistent_entries": consistent,
            "drifted_entries": drifted,
            "missing_entries": missing,
            "honorific_violations": len(honorific_hits),
            "honorific_examples": honorific_hits[:10],
        },
    }


# ---------------------------------------------------------------- G9 TOC
_TOC_HEAD_RE = re.compile(r"^\s*(?:table\s+of\s+contents|contents|विषय[\s\-]*सूची|अनुक्रमणिका|فہرست[\u064b-\u0652]*(?:\s+مضامین)?|مندرجات|பொருளடக்கம்|విషయ\s*సూచిక|সূচিপত্র|সূচীপত্ৰ|અનુક્રમણિકા|ਤਤਕਰਾ|ਵਿਸ਼ਾ[\s\-]*ਸੂਚੀ|ಪರಿವಿಡಿ|ഉള്ളടക്കം|ସୂଚୀପତ୍ର)\s*$", re.I | re.M)
_TOC_SEC_INLINE_RE = re.compile(
    r"^\s*(\d{1,2})\.\s*([A-Z](?:\s*\([ivx]+\))?|[^\n.]{2,90}?)(?:\s*\.{3,}\s*(\d+)|\s+(\d+))?\s*$"
)
_SPLIT_DOT_LEADER_RE = re.compile(r"\.{4,}\s*$")


def _extract_toc_structure(pdf_path: str, rtl: bool = False) -> Dict[str, Any]:
    doc = pymupdf.open(pdf_path)
    toc_pages: List[int] = []
    sections: List[Dict[str, Any]] = []
    split_leaders: List[Dict[str, Any]] = []
    try:
        in_toc = False
        for pn, pg in enumerate(doc, 1):
            txt = unicodedata.normalize("NFC", pg.get_text("text"))
            has_head = bool(_TOC_HEAD_RE.search(txt))
            has_dots = len(re.findall(r"\.{5,}", txt)) >= 1
            has_num_entries = len(re.findall(r"(?:^|\n)\s*\d{1,2}\.\s+", txt)) >= 2
            if has_head or (in_toc and (has_dots or has_num_entries)):
                in_toc = True
                toc_pages.append(pn)
            elif in_toc:
                break

        for pn in toc_pages:
            pg = doc[pn - 1]
            d = pg.get_text("dict")
            by_y: Dict[float, List[Dict[str, Any]]] = {}
            for b in d["blocks"]:
                for l in b.get("lines", []):
                    for s in l.get("spans", []):
                        if s["text"].strip():
                            oy = round(s["origin"][1] / 2.5) * 2.5
                            by_y.setdefault(oy, []).append(s)
            lines = []
            for oy in sorted(by_y):
                sps = by_y[oy] if rtl else sorted(by_y[oy], key=lambda s: s["bbox"][0])
                lt = unicodedata.normalize("NFC", " ".join(s["text"].strip() for s in sps)).strip()
                lines.append((oy, lt))

            for idx, (oy, lt) in enumerate(lines):
                if _SPLIT_DOT_LEADER_RE.search(lt):
                    # Check if page number dropped or wrapped to next line
                    nxt_num = (idx + 1 < len(lines) and re.fullmatch(r"\d{1,4}", lines[idx + 1][1]))
                    split_leaders.append({"page": pn, "line": lt[:70], "wrapped_page_num": bool(nxt_num)})
                m = re.match(r"^(\d{1,2})\.\s*(.*)$", lt)
                if m:
                    sec_num = int(m.group(1))
                    rest = m.group(2).strip()
                    sub_m = re.match(r"^([A-Z]\s*\([ivx]+\)|[A-Z])(?![A-Za-z])", rest)
                    key = f"{sec_num}:{sub_m.group(1).replace(' ', '')}" if sub_m else str(sec_num)
                    pnum_m = re.search(r"(\d{1,4})\s*$", rest)
                    pnum = pnum_m.group(1) if pnum_m else None
                    if pnum is None and idx + 1 < len(lines) and re.fullmatch(r"\d{1,4}", lines[idx + 1][1]):
                        pnum = lines[idx + 1][1]
                    # Also handle multi-line chapter TOC where page number sits 1-3 lines below
                    if pnum is None:
                        for k in range(idx + 1, min(idx + 4, len(lines))):
                            if re.match(r"^\d{1,2}\.\s", lines[k][1]):
                                break
                            if re.fullmatch(r"\d{1,4}", lines[k][1]):
                                pnum = lines[k][1]
                                break
                    sections.append({
                        "key": key,
                        "num": sec_num,
                        "page": pn,
                        "y": oy,
                        "ref_page": ascii_digits(pnum) if pnum else None,
                        "bullets": 0,
                        "raw": lt[:80],
                    })
                elif sections:
                    sections[-1]["bullets"] += lt.count("•")
    finally:
        doc.close()
    return {"toc_pages": toc_pages, "sections": sections, "split_leaders": split_leaders}


def g9_toc(source_pdf: str, output_pdf: str, target_lang: str = "hin") -> Dict[str, Any]:
    src = _extract_toc_structure(source_pdf)
    if not src["sections"]:
        return {
            "id": "G9",
            "name": "TOC",
            "status": "PASS",
            "value": 1.0,
            "threshold": config.THRESHOLDS["G9"],
            "details": {"note": "source has no numbered TOC"},
        }
    lang = gate_language(target_lang)
    out = _extract_toc_structure(output_pdf, rtl=bool(lang and lang.rtl))
    out_by_key: Dict[str, Dict[str, Any]] = {}
    for s in out["sections"]:
        out_by_key.setdefault(s["key"], s)
        # Also index by plain section number if unique
        out_by_key.setdefault(str(s["num"]), s)

    missing_sections: List[str] = []
    truncated_sections: List[Dict[str, Any]] = []
    page_ref_mismatches: List[Dict[str, Any]] = []
    complete_cnt = 0

    for s in src["sections"]:
        cand = out_by_key.get(s["key"]) or (out_by_key.get(str(s["num"])) if ":" not in s["key"] else None)
        if cand is None:
            missing_sections.append(s["key"])
            continue
        sec_ok = True
        if s["ref_page"] and cand["ref_page"] != s["ref_page"]:
            sec_ok = False
            page_ref_mismatches.append({"section": s["key"], "expected": s["ref_page"], "got": cand["ref_page"]})
        if s["bullets"] > 0 and cand["bullets"] < s["bullets"]:
            sec_ok = False
            truncated_sections.append({"section": s["key"], "expected_bullets": s["bullets"], "got_bullets": cand["bullets"]})
        if sec_ok:
            complete_cnt += 1

    # Check visual ordering of section numbers in output
    order_violations: List[Dict[str, Any]] = []
    nums_seq = [(s["page"], s["y"], s["num"], s["key"]) for s in out["sections"]]
    for i in range(len(nums_seq) - 1):
        if nums_seq[i][2] > nums_seq[i + 1][2]:
            order_violations.append({
                "page": nums_seq[i][0],
                "before": nums_seq[i][3],
                "after": nums_seq[i + 1][3],
            })

    total = len(src["sections"])
    ratio = complete_cnt / max(1, total)
    ok = (
        len(missing_sections) == 0
        and len(truncated_sections) == 0
        and len(page_ref_mismatches) == 0
        and len(order_violations) == 0
        and len(out["split_leaders"]) == 0
    )
    val = round(ratio if ok else min(ratio, 0.99), 4)
    return {
        "id": "G9",
        "name": "TOC",
        "status": "PASS" if ok else "FAIL",
        "value": val,
        "threshold": config.THRESHOLDS["G9"],
        "details": {
            "source_toc_pages": src["toc_pages"],
            "output_toc_pages": out["toc_pages"],
            "total_sections": total,
            "complete_sections": complete_cnt,
            "missing_sections": missing_sections,
            "truncated_sections": truncated_sections,
            "page_ref_mismatches": page_ref_mismatches,
            "order_violations": order_violations,
            "split_dot_leaders": len(out["split_leaders"]),
            "split_dot_leader_examples": out["split_leaders"][:10],
        },
    }


# ---------------------------------------------------------------- G11 Engineering
def g11_engineering(repo_root: Optional[Path] = None) -> Dict[str, Any]:
    root = repo_root or Path(__file__).resolve().parents[2]
    py = sys.executable
    checks: Dict[str, Any] = {}

    imp = subprocess.run(
        [py, str(root / "scripts" / "run_gpu_worker.py"), "--job-dir", "/tmp/publish_gate_imp", "--self-check-imports"],
        cwd=str(root),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    checks["headless_imports"] = {
        "ok": imp.returncode == 0 and "HEADLESS_IMPORTS_CLEAN" in imp.stdout,
        "rc": imp.returncode,
        "output": imp.stdout.strip()[-120:],
    }

    suite = [
        "tests/publish_gate",
        "tests/test_wp0_virtual_gpu_autoselect.py",
        "tests/test_wp1_stage8_floors_and_overflow.py",
        "tests/test_wp2_gates_and_export_blocking.py",
        "tests/test_wp3_entry_chunker_and_book_bible.py",
        "tests/test_code_self_audit.py",
        "tests/test_no_undefined_names_ast.py",
        "tests/test_single_final_pdf_rebuild_door.py",
        "tests/test_phase1_to_3_publisher_transcreation.py",
        "tests/test_multilang_bilingual_pass2_qa_and_ocr.py",
    ]
    pt = subprocess.run(
        [py, "-m", "pytest", "-q", *suite],
        cwd=str(root),
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    summary_ln = [ln.strip() for ln in pt.stdout.splitlines() if "passed" in ln or "failed" in ln]
    checks["pytest"] = {
        "ok": pt.returncode == 0,
        "rc": pt.returncode,
        "summary": summary_ln[-1] if summary_ln else pt.stdout[-200:],
    }

    all_ok = all(c["ok"] for c in checks.values())
    return {
        "id": "G11",
        "name": "Engineering",
        "status": "PASS" if all_ok else "FAIL",
        "value": all_ok,
        "threshold": config.THRESHOLDS["G11"],
        "details": checks,
    }


# ---------------------------------------------------------------- A1 Advisory
def a1_advisory(align_details: Dict[str, Any]) -> Dict[str, Any]:
    """Advisory-only QE ranking (never a pass/fail gate)."""
    ranked = sorted(
        align_details.get("lowest_cosine_pairs", []),
        key=lambda x: x.get("cos", 1.0),
    )[:15]
    return {
        "id": "A1",
        "name": "Advisory QE ranking (never a gate)",
        "status": "ADVISORY",
        "value": align_details.get("cosine_mean"),
        "threshold": None,
        "details": {
            "note": "Use for routing human post-editor attention only; never a pass/fail gate.",
            "lowest_similarity_segments": ranked,
        },
    }
