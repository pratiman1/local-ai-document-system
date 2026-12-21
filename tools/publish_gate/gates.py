"""Gate implementations. Each gate returns a dict:
{"id","name","status": PASS|FAIL|PENDING,"value","threshold","details"}.
PENDING means not implemented yet; it NEVER counts as a pass.
"""

from __future__ import annotations

import re

import numpy as np
import unicodedata
from collections import Counter
from typing import Any, Dict, List, Optional

from . import config
from .extract import Span, full_text, load_spans, page_rules, page_sizes

_LATIN_TOKEN = re.compile(r"[A-Za-z][A-Za-z.'\-@:/_]*")
_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")
_DEVA = re.compile(r"[\u0900-\u097F]")
_DEVA_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def _result(gid: str, name: str, status: str, value: Any, details: Any) -> Dict[str, Any]:
    return {
        "id": gid,
        "name": name,
        "status": status,
        "value": value,
        "threshold": config.THRESHOLDS.get(gid),
        "details": details,
    }


def pending(gid: str, name: str, why: str) -> Dict[str, Any]:
    return _result(gid, name, "PENDING", None, {"reason": why})


# ---------------------------------------------------------------- G1
def foreign_chars(text: str) -> List[Dict[str, str]]:
    """Letters/marks outside Devanagari and ASCII Latin, plus stray format chars (RTL marks etc.)."""
    bad: List[Dict[str, str]] = []
    for ch in text:
        o = ord(ch)
        if 0x0900 <= o <= 0x097F or o < 0x80 or ch in config.ALLOWED_FORMAT_CHARS:
            continue
        cat = unicodedata.category(ch)
        if cat[0] in ("L", "M") or cat == "Cf":
            bad.append({"char": ch, "codepoint": f"U+{o:04X}", "name": unicodedata.name(ch, "?")})
    return bad


def g1_script_purity(text: str) -> Dict[str, Any]:
    bad = foreign_chars(text)
    return _result("G1", "Script purity", "PASS" if not bad else "FAIL", len(bad), {"examples": bad[:30]})


# ---------------------------------------------------------------- G10
_ROMAN = re.compile(r"^(?=[MDCLXVImdclxvi])(?:M{0,4}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})|m{0,4}(?:cm|cd|d?c{0,3})(?:xc|xl|l?x{0,3})(?:ix|iv|v?i{0,3}))$")


def latin_leftovers(text: str, extra_allow: Optional[set] = None) -> List[str]:
    """Latin tokens outside the allow-list. A strict Roman numeral that is the first or last
    token of its line is treated as a running folio (owner decision, iteration 1)."""
    allow = extra_allow or set()
    out: List[str] = []
    for line in text.splitlines():
        words = line.split()
        edge = {words[0].strip(".,:;()●•"), words[-1].strip(".,:;()●•")} if words else set()
        for tok in _LATIN_TOKEN.findall(line):
            t = tok.strip(".'-:/_")
            if not t or t in allow:
                continue
            if any(p.match(t) for p in config.LATIN_ALLOW_PATTERNS):
                continue
            if t in edge and _ROMAN.match(t):
                continue
            out.append(t)
    return out


def g10_leftover_latin(text: str, extra_allow: Optional[set] = None) -> Dict[str, Any]:
    left = latin_leftovers(text, extra_allow)
    return _result(
        "G10", "Leftover Latin", "PASS" if not left else "FAIL", len(left),
        {"top": Counter(left).most_common(30)},
    )


# ---------------------------------------------------------------- zones
def _zone(span: Span, height: float) -> str:
    cy = (span.bbox[1] + span.bbox[3]) / 2.0
    if cy < height * config.HEADER_ZONE_FRAC:
        return "header"
    if cy > height * (1.0 - config.FOOTER_ZONE_FRAC):
        return "footer"
    return "body"


def _toc_pages(spans: List[Span]) -> set:
    cnt: Counter = Counter()
    for s in spans:
        if "..." in s.text or "\u2026" in s.text or "\u2024" in s.text:
            cnt[s.page] += 1
    return {p for p, c in cnt.items() if c >= 3}


# ---------------------------------------------------------------- G4
def g4_type_size(spans: List[Span], sizes: Dict[int, tuple]) -> Dict[str, Any]:
    toc = _toc_pages(spans)
    total = bad = 0
    per_page: Dict[int, Dict[str, Any]] = {}
    min_pt = None
    for s in spans:
        n = len(s.text.strip())
        zone = _zone(s, sizes[s.page][1])
        floor = config.BODY_FLOOR_PT if (zone == "body" and s.page not in toc) else config.SMALL_TEXT_FLOOR_PT
        total += n
        if s.size < floor:
            bad += n
            pp = per_page.setdefault(s.page, {"chars_below_floor": 0, "min_pt": s.size})
            pp["chars_below_floor"] += n
            pp["min_pt"] = min(pp["min_pt"], s.size)
            min_pt = s.size if min_pt is None else min(min_pt, s.size)
    return _result(
        "G4", "Type size", "PASS" if bad == 0 else "FAIL", bad,
        {
            "total_chars": total,
            "share_below_floor": round(bad / max(1, total), 4),
            "min_pt": min_pt,
            "floors": {"body": config.BODY_FLOOR_PT, "small": config.SMALL_TEXT_FLOOR_PT},
            "per_page": per_page,
            "note": "role classification is heuristic: header/footer zones and dot-leader (TOC) pages use the small floor",
        },
    )


# ---------------------------------------------------------------- G5
def g5_collisions(spans: List[Span], sizes: Dict[int, tuple], rules: Dict[int, List[tuple]]) -> Dict[str, Any]:
    strikes: List[Dict[str, Any]] = []
    overlaps: List[Dict[str, Any]] = []
    intrusions: List[Dict[str, Any]] = []

    by_page: Dict[int, List[Span]] = {}
    for s in spans:
        by_page.setdefault(s.page, []).append(s)

    for pn, sp_list in by_page.items():
        h = sizes[pn][1]
        for s in sp_list:
            x0, y0, x1, y1 = s.bbox
            hh = y1 - y0
            for rx0, ry, rx1 in rules.get(pn, []):
                if min(x1, rx1) - max(x0, rx0) > 2 and (y0 + 0.25 * hh) < ry < (y1 - 0.25 * hh):
                    strikes.append({"page": pn, "text": s.text[:30], "rule_y": round(ry, 1)})
                    break
        sp_sorted = sorted(sp_list, key=lambda s: (s.origin_y, s.bbox[0]))
        for i in range(len(sp_sorted)):
            a = sp_sorted[i]
            for j in range(i + 1, len(sp_sorted)):
                b = sp_sorted[j]
                dy = b.origin_y - a.origin_y
                if dy >= 0.55 * min(a.size, b.size):
                    break
                if a.block == b.block and a.line == b.line:
                    continue
                ix = min(a.bbox[2], b.bbox[2]) - max(a.bbox[0], b.bbox[0])
                if ix <= 1:
                    continue
                if dy < 0.2 * min(a.size, b.size):
                    # same baseline: adjacent words may touch; only real superimposition counts
                    wmin = min(a.bbox[2] - a.bbox[0], b.bbox[2] - b.bbox[0])
                    if wmin <= 0 or ix / wmin <= 0.3:
                        continue
                overlaps.append({"page": pn, "a": a.text[:20], "b": b.text[:20], "baseline_gap": round(dy, 2),
                                 "devanagari": bool(_DEVA.search(a.text) or _DEVA.search(b.text))})
        blocks: Dict[int, List[Span]] = {}
        for s in sp_list:
            blocks.setdefault(s.block, []).append(s)
        for bid, bl in blocks.items():
            if all(_zone(s, h) != "body" for s in bl):
                lines = {s.line for s in bl}
                chars = sum(len(s.text) for s in bl)
                if len(lines) >= 3 or chars >= 200:
                    intrusions.append({"page": pn, "block": bid, "lines": len(lines), "chars": chars})

    n = len(strikes) + len(overlaps) + len(intrusions)
    unverified = [o for o in overlaps if o.get("devanagari")]
    reliable = [o for o in overlaps if not o.get("devanagari")]
    n = len(strikes) + len(reliable) + len(intrusions)
    if n > 0:
        status = "FAIL"
    elif unverified:
        status = "PENDING"  # extracted bboxes of shaped Devanagari are unreliable; needs raster ink check
    else:
        status = "PASS"
    return _result(
        "G5", "Collisions", status, n,
        {
            "rule_strike_through": len(strikes),
            "text_overlap": len(reliable),
            "devanagari_bbox_overlaps_unverified": len(unverified),
            "body_in_header_footer": len(intrusions),
            "note": "bbox overlaps involving Devanagari are not counted: extraction bboxes of HarfBuzz-shaped text over-report (verified visually on golden p.4). Raster ink check is the next harness task.",
            "examples": {"strikes": strikes[:10], "overlaps": reliable[:10], "intrusions": intrusions[:10]},
        },
    )


# ---------------------------------------------------------------- G8
def normalise_numbers(text: str) -> List[str]:
    t = unicodedata.normalize("NFC", text).translate(_DEVA_DIGITS)
    return [n.replace(",", "") for n in _NUM.findall(t)]


def g8_numbers(source_text: str, target_text: str) -> Dict[str, Any]:
    src = Counter(normalise_numbers(source_text))
    tgt = set(normalise_numbers(target_text))
    missing = {n: c for n, c in src.items() if n not in tgt}
    present = sum(c for n, c in src.items() if n in tgt)
    total = sum(src.values())
    ratio = present / total if total else 1.0
    return _result(
        "G8", "Numbers/dates", "PASS" if ratio >= config.THRESHOLDS["G8"] else "FAIL",
        round(ratio, 4), {"source_numbers": total, "missing": dict(list(missing.items())[:40])},
    )


# ---------------------------------------------------------------- G3 (heuristic only)
def fragment_heuristic(pdf_path: str) -> int:
    """Paragraph blocks ending without a terminal mark (informational until G2 alignment exists)."""
    import pymupdf

    n = 0
    doc = pymupdf.open(pdf_path)
    try:
        for page in doc:
            for b in page.get_text("blocks"):
                t = " ".join(str(b[4]).split())
                if len(t.split()) >= 8 and not re.search(r"[\u0964\u0965.?!\u201d\"')]\s*$", t):
                    n += 1
    finally:
        doc.close()
    return n


def source_numbers_text(pdf_path: str) -> str:
    """Source text for G8: drops header/footer-zone lines and bare first/last-line folios
    (owner decision, iteration 1). TOC page references stay in."""
    spans = load_spans(pdf_path)
    sizes = page_sizes(pdf_path)
    lines: Dict[tuple, List[Span]] = {}
    for s in spans:
        lines.setdefault((s.page, s.block, s.line), []).append(s)
    per_page: Dict[int, List[tuple]] = {}
    for (pn, b, l), sp in lines.items():
        per_page.setdefault(pn, []).append((sp[0].bbox[1], " ".join(x.text for x in sp), _zone(sp[0], sizes[pn][1])))
    kept: List[str] = []
    bare = re.compile(r"^\s*(?:\d{1,4}|[ivxlcdmIVXLCDM]{1,7})\s*$")
    for pn in sorted(per_page):
        rows = sorted(per_page[pn])
        for idx, (_y, txt, zone) in enumerate(rows):
            if zone != "body":
                continue
            if bare.match(txt) and idx in (0, len(rows) - 1):
                continue
            kept.append(txt)
    return "\n".join(kept)


# ---------------------------------------------------------------- G6
def _pdftotext_pages(pdf_path: str) -> Optional[List[str]]:
    import shutil
    import subprocess

    exe = shutil.which("pdftotext") or "/opt/homebrew/bin/pdftotext"
    try:
        proc = subprocess.run([exe, "-enc", "UTF-8", pdf_path, "-"], capture_output=True, timeout=120, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return [unicodedata.normalize("NFC", p) for p in proc.stdout.decode("utf-8", "replace").split("\f")]


def _is_deva_letter(ch: str) -> bool:
    return 0x0900 <= ord(ch) <= 0x097F and ch not in "\u0964\u0965"


def count_glued_wraps(pdf_path: str) -> int:
    """Consecutive lines of the same block where Devanagari ends one line and starts the next
    with no real U+0020 between them (audit examples: जिन्होंनेविशेष)."""
    import pymupdf

    n = 0
    doc = pymupdf.open(pdf_path)
    try:
        for page in doc:
            for b in page.get_text("rawdict").get("blocks", []):
                lines = b.get("lines", [])
                for i in range(len(lines) - 1):
                    chars = [c["c"] for sp in lines[i]["spans"] for c in sp["chars"]]
                    if not chars:
                        continue
                    last = chars[-1]
                    if last.isspace() or last in "-\u2010\u2011\u00ad":
                        continue
                    nxt = [c["c"] for sp in lines[i + 1]["spans"] for c in sp["chars"]]
                    if nxt and not nxt[0].isspace() and _is_deva_letter(last) and _is_deva_letter(nxt[0]):
                        n += 1
    finally:
        doc.close()
    return n


def g6_text_layer(pdf_path: str) -> Dict[str, Any]:
    from difflib import SequenceMatcher

    from .extract import page_texts

    pt = _pdftotext_pages(pdf_path)
    if pt is None:
        return pending("G6", "Text layer", "pdftotext not available")
    mu = page_texts(pdf_path)
    ws = re.compile(r"\s+")
    tot = err = 0
    words_pt = words_mu = 0
    for a, b in zip(pt, mu):
        a_c, b_c = ws.sub("", a), ws.sub("", b)
        tot += max(len(a_c), len(b_c))
        if a_c != b_c:
            err += int(round((1.0 - SequenceMatcher(None, a_c, b_c, autojunk=False).ratio()) * max(len(a_c), len(b_c))))
        words_pt += len(a.split())
        words_mu += len(b.split())
    cer = err / tot if tot else 0.0
    glued = count_glued_wraps(pdf_path)
    ok = cer <= 0.001 and words_pt == words_mu and glued == 0
    return _result(
        "G6", "Text layer", "PASS" if ok else "FAIL", glued,
        {
            "cer_pdftotext_vs_pymupdf": round(cer, 5),
            "word_count_pdftotext": words_pt,
            "word_count_pymupdf": words_mu,
            "word_parity": words_pt == words_mu,
            "glued_line_wraps": glued,
            "limits": {"cer": 0.001, "word_parity": True, "glued": 0},
            "note": "compares two extractors; comparison with the document model is added with WP4",
        },
    )


def run_all(source_pdf: str, output_pdf: str, extra_allow: Optional[set] = None, embed_fn=None) -> Dict[str, Any]:
    spans = load_spans(output_pdf)
    sizes = page_sizes(output_pdf)
    rules = page_rules(output_pdf)
    out_text = full_text(output_pdf)
    src_text = source_numbers_text(source_pdf)
    g2, g3 = g2_g3_alignment(source_pdf, output_pdf, embed_fn)
    gates = {
        "G1": g1_script_purity(out_text),
        "G2": g2,
        "G3": g3,
        "G4": g4_type_size(spans, sizes),
        "G5": g5_collisions(spans, sizes, rules),
        "G6": g6_text_layer(output_pdf),
        "G7": pending("G7", "Consistency", "needs locked bible"),
        "G8": g8_numbers(src_text, out_text),
        "G9": pending("G9", "TOC", "TOC structure check not implemented yet"),
        "G10": g10_leftover_latin(out_text, extra_allow),
        "G11": pending("G11", "Engineering", "run pytest suite separately"),
    }
    gates["G3"].setdefault("details", {})["heuristic_unterminated_blocks"] = fragment_heuristic(output_pdf)
    implemented = [g for g in gates.values() if g["status"] != "PENDING"]
    return {
        "source": source_pdf,
        "output": output_pdf,
        "gates": gates,
        "summary": {
            "pass": sum(1 for g in implemented if g["status"] == "PASS"),
            "fail": sum(1 for g in implemented if g["status"] == "FAIL"),
            "pending": sum(1 for g in gates.values() if g["status"] == "PENDING"),
            "all_gates_passed": all(g["status"] == "PASS" for g in gates.values()),
        },
    }


def g2_g3_alignment(source_pdf: str, output_pdf: str, embed_fn=None):
    """Returns (G2, G3). PENDING (never PASS) when the embedder cannot load."""
    from . import align as al
    from .extract import body_text

    try:
        src = al.split_sentences_en(body_text(source_pdf))
        tgt = al.split_sentences_hi(body_text(output_pdf))
        res = al.align(src, tgt, embed_fn or al.labse_embed)
    except Exception as exc:  # model missing / offline: report, never pass silently
        why = f"alignment unavailable: {type(exc).__name__}: {exc}"
        return pending("G2", "Completeness", why), pending("G3", "Fragments", why)
    unal = res["unaligned_src"]
    cos = [p["cos"] for p in res["pairs"]]
    d2 = {
        "source_sentences": len(src),
        "target_sentences": len(tgt),
        "aligned_pairs": len(res["pairs"]),
        "weak_pairs_below_min_cosine": len(res.get("weak_pairs", [])),
        "min_cosine_used": al.ALIGN_MIN_COSINE,
        "cosine_mean": round(float(np.mean(cos)), 4) if cos else None,
        "unaligned_source_examples": [src[k][:90] for k in unal[:12]],
        "length_band": "not calibrated: needs approved pages from the editor",
    }
    g2 = _result("G2", "Completeness", "FAIL" if unal else "PENDING", len(unal), d2)
    if not unal:
        g2["details"]["reason"] = "0 unaligned, but the paragraph length band is not calibrated yet"
    frs = al.fragments(src, tgt, res)
    g3 = _result("G3", "Fragments", "PASS" if not frs else "FAIL", len(frs), {"examples": frs[:15]})
    return g2, g3
