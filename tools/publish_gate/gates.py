"""Gate implementations. Each gate returns a dict:
{"id","name","status": PASS|FAIL|PENDING,"value","threshold","details"}.
PENDING means not implemented yet; it NEVER counts as a pass.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Any, Dict, List, Optional

from . import config
from .extract import Span, full_text, load_spans, page_rules, page_sizes

_LATIN_TOKEN = re.compile(r"[A-Za-z][A-Za-z.'\-@:/_]*")
_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")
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
def latin_leftovers(text: str, extra_allow: Optional[set] = None) -> List[str]:
    allow = extra_allow or set()
    out: List[str] = []
    for tok in _LATIN_TOKEN.findall(text):
        t = tok.strip(".'-:/_")
        if not t or t in allow:
            continue
        if any(p.match(t) for p in config.LATIN_ALLOW_PATTERNS):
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
        for i in range(len(sp_list)):
            a = sp_list[i]
            for j in range(i + 1, min(i + 40, len(sp_list))):
                b = sp_list[j]
                if a.block == b.block and a.line == b.line:
                    continue
                ix = min(a.bbox[2], b.bbox[2]) - max(a.bbox[0], b.bbox[0])
                iy = min(a.bbox[3], b.bbox[3]) - max(a.bbox[1], b.bbox[1])
                if ix > 1 and iy > 1:
                    amin = min((a.bbox[2] - a.bbox[0]) * (a.bbox[3] - a.bbox[1]), (b.bbox[2] - b.bbox[0]) * (b.bbox[3] - b.bbox[1]))
                    if amin > 0 and (ix * iy) / amin > 0.3:
                        overlaps.append({"page": pn, "a": a.text[:20], "b": b.text[:20]})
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
    return _result(
        "G5", "Collisions", "PASS" if n == 0 else "FAIL", n,
        {
            "rule_strike_through": len(strikes),
            "text_overlap": len(overlaps),
            "body_in_header_footer": len(intrusions),
            "examples": {"strikes": strikes[:10], "overlaps": overlaps[:10], "intrusions": intrusions[:10]},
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


def run_all(source_pdf: str, output_pdf: str, extra_allow: Optional[set] = None) -> Dict[str, Any]:
    spans = load_spans(output_pdf)
    sizes = page_sizes(output_pdf)
    rules = page_rules(output_pdf)
    out_text = full_text(output_pdf)
    src_text = full_text(source_pdf)
    gates = {
        "G1": g1_script_purity(out_text),
        "G2": pending("G2", "Completeness", "needs LaBSE sentence alignment (dependency not installed yet)"),
        "G3": pending("G3", "Fragments", "needs G2 alignment; heuristic count in details"),
        "G4": g4_type_size(spans, sizes),
        "G5": g5_collisions(spans, sizes, rules),
        "G6": pending("G6", "Text layer", "needs pdftotext (poppler) + document model"),
        "G7": pending("G7", "Consistency", "needs locked bible"),
        "G8": g8_numbers(src_text, out_text),
        "G9": pending("G9", "TOC", "TOC structure check not implemented yet"),
        "G10": g10_leftover_latin(out_text, extra_allow),
        "G11": pending("G11", "Engineering", "run pytest suite separately"),
    }
    gates["G3"]["details"]["heuristic_unterminated_paragraphs"] = fragment_heuristic(output_pdf)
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
