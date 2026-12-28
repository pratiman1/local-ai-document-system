"""Gate implementations. Each gate returns a dict:
{"id","name","status": PASS|FAIL|PENDING,"value","threshold","details"}.
PENDING means not implemented yet; it NEVER counts as a pass.
"""

from __future__ import annotations

import re

import numpy as np
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

from . import config
from .extract import Span, body_blocks, full_text, load_spans, page_rules, page_sizes, read_pages
from .languages import BIDI_CONTROLS, GateLanguage, ascii_digits, gate_language

_LATIN_TOKEN = re.compile(r"[A-Za-z][A-Za-z.'\-@:/_]*")
_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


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
def _require(target_lang: str) -> GateLanguage:
    lang = gate_language(target_lang)
    if lang is None:
        raise ValueError(f"no publishing gate rules for language {target_lang!r}")
    return lang


def foreign_chars(text: str, target_lang: str = "hin") -> List[Dict[str, str]]:
    """Letters/marks outside the target script and ASCII Latin, plus stray format chars (RTL marks etc.)."""
    lang = _require(target_lang)
    bad: List[Dict[str, str]] = []
    for ch in text:
        o = ord(ch)
        if o < 0x80 or lang.has(ch) or ch in config.ALLOWED_FORMAT_CHARS or (lang.rtl and ch in BIDI_CONTROLS):
            continue
        if 0xFB00 <= o <= 0xFB06:
            continue  # "fi" and other joined Latin letters are how extraction reports a ligature
        cat = unicodedata.category(ch)
        if cat[0] in ("L", "M") or cat == "Cf":
            bad.append({"char": ch, "codepoint": f"U+{o:04X}", "name": unicodedata.name(ch, "?")})
    return bad


def g1_script_purity(text: str, target_lang: str = "hin") -> Dict[str, Any]:
    bad = foreign_chars(text, target_lang)
    return _result("G1", "Script purity", "PASS" if not bad else "FAIL", len(bad), {"examples": bad[:30]})


# ---------------------------------------------------------------- G10
_ROMAN = re.compile(r"^(?=[MDCLXVImdclxvi])(?:M{0,4}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})|m{0,4}(?:cm|cd|d?c{0,3})(?:xc|xl|l?x{0,3})(?:ix|iv|v?i{0,3}))$")


def latin_leftovers(text: str, extra_allow: Optional[set] = None) -> List[str]:
    """Latin tokens outside the allow-list. A strict Roman numeral that is the first or last
    token of its line is treated as a running folio (owner decision, iteration 1); parenthesized
    lowercase Roman TOC sub-section markers (`6. F (ii) .... 305`) are likewise structural TOC keys."""
    allow = extra_allow or set()
    out: List[str] = []
    for line in text.splitlines():
        words = line.split()
        edge = {words[0].strip(".,:;()●•"), words[-1].strip(".,:;()●•")} if words else set()
        is_toc_subsec = bool(re.match(r"^\s*\d{1,2}\.\s*[A-Z]\s*\([ivxlcdm]+\)", line))
        for tok in _LATIN_TOKEN.findall(line):
            t = tok.strip(".'-:/_")
            if not t or t in allow:
                continue
            if any(p.match(t) for p in config.LATIN_ALLOW_PATTERNS):
                continue
            if t in edge and _ROMAN.match(t):
                continue
            if is_toc_subsec and _ROMAN.match(t):
                continue
            out.append(t)
    return out


def g10_leftover_latin(text: str, extra_allow: Optional[set] = None, target_lang: str = "hin") -> Dict[str, Any]:
    if _require(target_lang).code == "eng":
        return _result("G10", "Leftover Latin", "PASS", 0, {"note": "not applicable to English output"})
    left = latin_leftovers(text, extra_allow)
    return _result(
        "G10", "Leftover Latin", "PASS" if not left else "FAIL", len(left),
        {"top": Counter(left).most_common(30)},
    )


# ---------------------------------------------------------------- zones
def _header_cutoff_y(height: float, page_rule_list: Optional[List[tuple]] = None) -> float:
    base = height * config.HEADER_ZONE_FRAC
    if page_rule_list:
        top_rules = [ry for rx0, ry, rx1 in page_rule_list if ry <= height * 0.22 and (rx1 - rx0) >= 120]
        if top_rules:
            return max(base, max(top_rules) + 1.0)
    return base


def _zone(span: Span, height: float, page_rule_list: Optional[List[tuple]] = None) -> str:
    cy = (span.bbox[1] + span.bbox[3]) / 2.0
    if cy < _header_cutoff_y(height, page_rule_list):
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
    body_tot = body_sub7 = 0
    per_page: Dict[int, Dict[str, Any]] = {}
    min_pt = None
    for s in spans:
        n = len(s.text.strip())
        zone = _zone(s, sizes[s.page][1])
        is_body_prose = (zone == "body" and s.page not in toc)
        floor = config.BODY_FLOOR_PT if is_body_prose else config.SMALL_TEXT_FLOOR_PT
        total += n
        if is_body_prose:
            body_tot += n
            if s.size < 7.0:
                body_sub7 += n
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
            "body_sub_7pt_share": round(body_sub7 / max(1, body_tot), 4),
            "min_pt": min_pt,
            "floors": {"body": config.BODY_FLOOR_PT, "small": config.SMALL_TEXT_FLOOR_PT},
            "per_page": per_page,
            "note": "role classification is heuristic: header/footer zones and dot-leader (TOC) pages use the small floor",
        },
    )


# ---------------------------------------------------------------- G5
def g5_collisions(
    spans: List[Span], sizes: Dict[int, tuple], rules: Dict[int, List[tuple]], target_lang: str = "hin"
) -> Dict[str, Any]:
    lang = gate_language(target_lang)

    def shaped(text: str) -> bool:
        return lang is not None and lang.code != "eng" and any(lang.has(c) for c in text)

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
                                 "devanagari": shaped(a.text) or shaped(b.text)})
        p_rules = rules.get(pn, [])
        blocks: Dict[int, List[Span]] = {}
        for s in sp_list:
            blocks.setdefault(s.block, []).append(s)
        for bid, bl in blocks.items():
            if all(_zone(s, h, p_rules) != "body" for s in bl):
                lines = {s.line for s in bl}
                chars = sum(len(s.text) for s in bl)
                words = sum(len(s.text.split()) for s in bl)
                if len(lines) >= 3 or chars >= 200 or words >= 10:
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
            "shaped_script_bbox_overlaps_unverified": len(unverified),
            "body_in_header_footer": len(intrusions),
            "note": "bbox overlaps involving shaped Indic or Arabic text are not counted: extraction bboxes of HarfBuzz-shaped text over-report (verified visually on golden p.4). Raster ink check is the next harness task.",
            "examples": {"strikes": strikes[:10], "overlaps": reliable[:10], "intrusions": intrusions[:10]},
        },
    )


# ---------------------------------------------------------------- G8
def normalise_numbers(text: str) -> List[str]:
    t = ascii_digits(unicodedata.normalize("NFC", text))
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
def fragment_heuristic(pdf_path: str, target_lang: str = "hin") -> int:
    """Paragraph blocks ending without a terminal mark (informational until G2 alignment exists)."""
    import pymupdf

    n = 0
    ends = re.escape(_require(target_lang).ends)
    doc = pymupdf.open(pdf_path)
    try:
        for page in doc:
            for b in page.get_text("blocks"):
                t = " ".join(str(b[4]).split())
                if len(t.split()) >= 8 and not re.search(rf"[{ends}\u201d\"')]\s*$", t):
                    n += 1
    finally:
        doc.close()
    return n


def source_numbers_text(pdf_path: str) -> str:
    """Source text for G8: groups spans by visual baseline `(page, round(origin_y))` sorted by
    `bbox.x0` (so kerning-split digits like `3020` + `20` on the same baseline reconstruct as
    `302020` instead of scrambling out of stream order), and drops header/footer-zone lines and
    bare first/last-line folios (owner decision, iteration 1). TOC page references stay in."""
    spans = load_spans(pdf_path)
    sizes = page_sizes(pdf_path)
    lines: Dict[tuple, List[Span]] = {}
    for s in spans:
        base_key = round(float(s.origin_y or s.bbox[1]) * 2.0) / 2.0
        lines.setdefault((s.page, base_key), []).append(s)
    per_page: Dict[int, List[tuple]] = {}
    for (pn, _bk), sp in lines.items():
        sp_sorted = sorted(sp, key=lambda x: x.bbox[0])
        joined_parts: List[str] = []
        for idx_s, cur_s in enumerate(sp_sorted):
            if idx_s == 0:
                joined_parts.append(cur_s.text)
                continue
            prev_s = sp_sorted[idx_s - 1]
            gap = float(cur_s.bbox[0]) - float(prev_s.bbox[2])
            if gap <= 1.2 and not prev_s.text.endswith(" ") and not cur_s.text.startswith(" "):
                joined_parts.append(cur_s.text)
            else:
                joined_parts.append(" " + cur_s.text)
        per_page.setdefault(pn, []).append((sp_sorted[0].bbox[1], "".join(joined_parts), _zone(sp_sorted[0], sizes[pn][1])))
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
    import time

    exe = shutil.which("pdftotext") or "/opt/homebrew/bin/pdftotext"
    timed_out = False
    try:
        proc = subprocess.run([exe, "-enc", "UTF-8", pdf_path, "-"], capture_output=True, timeout=120, check=False)
        if proc.returncode == 0:
            return [unicodedata.normalize("NFC", p) for p in proc.stdout.decode("utf-8", "replace").split("\f")]
        return None
    except subprocess.TimeoutExpired:
        # Large 300+ page scientific PDFs can stall single-shot pdftotext; fall back to bounded page chunks.
        timed_out = True
    except (OSError, subprocess.SubprocessError):
        return None
    if not timed_out:
        return None

    try:
        import pymupdf

        doc = pymupdf.open(pdf_path)
        try:
            page_count = len(doc)
        finally:
            doc.close()
    except Exception:
        return None
    if page_count <= 0:
        return None

    chunk_size = 15
    ranges = [(start, min(page_count, start + chunk_size - 1)) for start in range(1, page_count + 1, chunk_size)]
    deadline = time.monotonic() + 480.0

    def _run_chunk(bounds: tuple) -> Optional[List[str]]:
        start_p, end_p = bounds
        remaining = deadline - time.monotonic()
        if remaining <= 1.0:
            return None
        try:
            c_proc = subprocess.run(
                [exe, "-f", str(start_p), "-l", str(end_p), "-enc", "UTF-8", pdf_path, "-"],
                capture_output=True,
                timeout=min(90.0, remaining),
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if c_proc.returncode != 0:
            return None
        parts = [unicodedata.normalize("NFC", p) for p in c_proc.stdout.decode("utf-8", "replace").split("\f")]
        expected = (end_p - start_p) + 1
        if len(parts) > expected and parts[-1] == "":
            parts = parts[:expected]
        return parts

    pages_out: List[str] = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(_run_chunk, ranges))
    for chunk_pages in results:
        if chunk_pages is None:
            return None
        pages_out.extend(chunk_pages)
    return pages_out if len(pages_out) >= page_count else None


def count_glued_wraps(pdf_path: str, target_lang: str = "hin") -> int:
    """Counts content-stream line wraps missing a real U+0020 space (via pypdf content-stream
    extraction; rawdict fallback if pypdf is unavailable)."""
    try:
        from pypdf import PdfReader

        reader = PdfReader(pdf_path)
        wraps = 0
        for pg in reader.pages:
            t = unicodedata.normalize("NFC", pg.extract_text() or "")
            lns = [ln for ln in t.splitlines() if ln.strip()]
            for i in range(len(lns) - 1):
                if not lns[i].endswith((" ", "-", "\u2010", "\u2011", "\u2013", "\u00ad")) and not lns[i + 1].startswith(" "):
                    wraps += 1
        return wraps
    except ImportError:
        pass

    import pymupdf

    lang = _require(target_lang)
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
                    if nxt and not nxt[0].isspace() and lang.is_letter(last) and lang.is_letter(nxt[0]):
                        n += 1
    finally:
        doc.close()
    return n


def g6_text_layer(pdf_path: str, target_lang: str = "hin") -> Dict[str, Any]:
    from difflib import SequenceMatcher

    from .extract import page_texts

    pt = _pdftotext_pages(pdf_path)
    if pt is None:
        return pending("G6", "Text layer", "pdftotext is missing, failed or took over 120 seconds")
    mu = page_texts(pdf_path)
    rtl = _require(target_lang).rtl
    if rtl:
        # The two extractors mark direction differently, which is no difference in the text.
        drop = dict.fromkeys(map(ord, BIDI_CONTROLS))
        pt, mu = ([unicodedata.normalize("NFKC", p.translate(drop)) for p in pages] for pages in (pt, mu))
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
    glued = count_glued_wraps(pdf_path, target_lang)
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


def visual_block_fragments(
    source_pdf: str, output_pdf: str, toc_pages: Optional[set] = None, target_lang: str = "hin"
) -> List[Dict[str, Any]]:
    """Detects visual body paragraphs on rendered pages that end mid-sentence (no terminal
    danda/?/!/quote) where the source page is not continuing a sentence across a page break.
    In right-to-left output the text layer is read in its own order, and horizontal positions are not used."""
    import pymupdf

    en_term = re.compile(r"[.?!][\"\u201d\u2019')\]]*\s*$")
    lang = _require(target_lang)
    hi_term = lang.terminal()
    strong = lang.strong_ends()
    imprint_re = re.compile(r"\bISBN\b|all\s+rights\s+reserved|सर्वाधिकार\s+सुरक्षित|पंजीकृत\s+कार्यालय|جملہ\s+حقوق\s+محفوظ", re.I)
    dangling_tail_re = lang.dangling_tail

    out_rules = page_rules(output_pdf)
    src_rules = page_rules(source_pdf)
    src_pages = read_pages(source_pdf)
    out_pages = read_pages(output_pdf)
    skip_toc = set(toc_pages or set())
    frags: List[Dict[str, Any]] = []
    for pn in range(1, len(out_pages) + 1):
        if pn in skip_toc:
            continue
        pg = out_pages[pn - 1]
        raw_txt = unicodedata.normalize("NFC", pg.text)
        if len(raw_txt.split()) < 25 or imprint_re.search(raw_txt) or raw_txt.count("•") >= 5:
            continue
        h = pg.height
        hdr_y = h * config.HEADER_ZONE_FRAC
        d = pg.dict
        by_base: Dict[float, List[Dict[str, Any]]] = {}
        for b in d["blocks"]:
            for l in b.get("lines", []):
                for s in l.get("spans", []):
                    if not s["text"].strip():
                        continue
                    cy = (s["bbox"][1] + s["bbox"][3]) / 2.0
                    if cy < hdr_y or cy > h * (1.0 - config.FOOTER_ZONE_FRAC):
                        continue
                    oy = round(s["origin"][1] / 2.5) * 2.5
                    by_base.setdefault(oy, []).append(s)
        lines = []
        for oy in sorted(by_base):
            sps = by_base[oy] if lang.rtl else sorted(by_base[oy], key=lambda s: s["bbox"][0])
            txt = unicodedata.normalize("NFC", " ".join(s["text"].strip() for s in sps)).strip()
            sz = max(s["size"] for s in sps)
            bold = all("bold" in s.get("font", "").lower() or "extrab" in s.get("font", "").lower() for s in sps)
            lines.append({"oy": oy, "x0": sps[0]["bbox"][0], "x1": sps[-1]["bbox"][2], "sz": sz, "bold": bold, "txt": txt})

        # Nastaliq lines stand far apart for their size, so a paragraph gap is judged by the page's own line pitch.
        pitches = sorted(b["oy"] - a["oy"] for a, b in zip(lines, lines[1:]) if b["oy"] - a["oy"] >= 12.0)
        rtl_gap = 1.25 * pitches[len(pitches) // 2] if lang.rtl and pitches else 0.0

        vblocks: List[List[Dict[str, Any]]] = []
        for ln in lines:
            if not vblocks:
                vblocks.append([ln])
                continue
            prev = vblocks[-1][-1]
            dy = ln["oy"] - prev["oy"]
            prev_terminated = bool(hi_term.search(prev["txt"])) or any(ch in prev["txt"][-10:] for ch in strong)
            new_indent = not lang.rtl and prev_terminated and (ln["x0"] - prev["x0"] > 15 and prev["x1"] < pg.width * 0.72)
            standalone_subhead = (
                not lang.rtl
                and prev_terminated
                and len(ln["txt"].split()) <= 4
                and ln["x1"] < pg.width * 0.50
                and not any(ch in ln["txt"] for ch in lang.ends + ",;()")
            )
            if dy > max(22.0, 2.5 * max(prev["sz"], ln["sz"]), rtl_gap) or (not lang.rtl and abs(ln["x0"] - prev["x0"]) > 80) or new_indent or standalone_subhead:
                vblocks.append([ln])
            else:
                vblocks[-1].append(ln)

        src_ends_mid = False
        if pn <= len(src_pages):
            spg = src_pages[pn - 1]
            sh = spg.height
            shdr_y = _header_cutoff_y(sh, src_rules.get(pn))
            sblks = [
                " ".join(str(b[4]).split())
                for b in spg.blocks
                if shdr_y <= (b[1] + b[3]) / 2.0 <= sh * (1.0 - config.FOOTER_ZONE_FRAC)
                and str(b[4]).strip()
            ]
            if sblks and not en_term.search(sblks[-1]):
                src_ends_mid = True

        for bi, vb in enumerate(vblocks):
            full = " ".join(x["txt"] for x in vb).strip()
            last_ln = vb[-1]["txt"].strip()
            is_last = (bi == len(vblocks) - 1)
            if is_last and src_ends_mid:
                continue
            words = full.split()
            # Skip 1-line headings (e.g. chapter/section titles) unless clearly dangling/parenthetical
            if len(vb) == 1 and len(words) <= 5 and not full.startswith(("(", "•")):
                if not dangling_tail_re.search(full) and (vb[0]["bold"] or not re.search(r"[,;:?]", full)):
                    # Distinguish 2-word truncated bio orphan (e.g. subject + place with unclosed clause)
                    if len(words) == 1 or vb[0]["bold"] or re.match(r"^(?:अध्याय|खंड|भाग|प्रस्तावना|भूमिका|باب|فصل|حصہ|مقدمہ)\b", full):
                        continue
            # Skip complete nominal bullet items (e.g. award titles with year/parenthesis and no dangling tail)
            if full.startswith("•") and not dangling_tail_re.search(full) and len(words) >= 6:
                continue
            has_term = bool(hi_term.search(last_ln)) or any(ch in last_ln[-12:] for ch in strong)
            if not has_term:
                frags.append({"page": pn, "block": bi, "lines": len(vb), "tail": last_ln[-80:]})
    return frags


def run_all(
    source_pdf: str,
    output_pdf: str,
    extra_allow: Optional[set] = None,
    embed_fn=None,
    bible: Optional[Dict[str, Any]] = None,
    run_g11: bool = True,
    target_lang: str = "hin",
) -> Dict[str, Any]:
    from .toc_and_bible import a1_advisory, g7_consistency, g9_toc, g11_engineering

    # The text-layer check waits on another program, so it runs beside the page reading.
    pool = ThreadPoolExecutor(max_workers=1)
    text_layer = pool.submit(g6_text_layer, output_pdf, target_lang) if gate_language(target_lang) else None
    pool.shutdown(wait=False)
    spans = load_spans(output_pdf)
    sizes = page_sizes(output_pdf)
    rules = page_rules(output_pdf)
    out_text = full_text(output_pdf)
    src_full = full_text(source_pdf)
    src_num_text = source_numbers_text(source_pdf)
    known = gate_language(target_lang) is not None
    unknown = f"no publishing gate rules for language {target_lang!r}"
    g9 = g9_toc(source_pdf, output_pdf, target_lang)
    src_toc_pgs = set(g9["details"].get("source_toc_pages") or [])
    out_toc_pgs = set(g9["details"].get("output_toc_pages") or []) | _toc_pages(spans)
    if known:
        g2, g3 = g2_g3_alignment(
            source_pdf,
            output_pdf,
            embed_fn,
            toc_pages=out_toc_pgs,
            source_toc_pages=src_toc_pgs,
            target_lang=target_lang,
        )
    else:
        g2, g3 = pending("G2", "Completeness", unknown), pending("G3", "Fragments", unknown)
    gates = {
        "G1": g1_script_purity(out_text, target_lang) if known else pending("G1", "Script purity", unknown),
        "G2": g2,
        "G3": g3,
        "G4": g4_type_size(spans, sizes),
        "G5": g5_collisions(spans, sizes, rules, target_lang),
        "G6": text_layer.result() if text_layer else pending("G6", "Text layer", unknown),
        "G7": g7_consistency(src_full, out_text, bible, target_lang),
        "G8": g8_numbers(src_num_text, out_text),
        "G9": g9,
        "G10": g10_leftover_latin(out_text, extra_allow, target_lang) if known else pending("G10", "Leftover Latin", unknown),
        "G11": g11_engineering() if run_g11 else pending("G11", "Engineering", "skipped via --skip-g11"),
    }
    advisory = {"A1": a1_advisory(g2.get("details", {}))}
    implemented = [g for g in gates.values() if g["status"] != "PENDING"]
    return {
        "source": source_pdf,
        "target_lang": target_lang,
        "output": output_pdf,
        "gates": gates,
        "advisory": advisory,
        "summary": {
            "pass": sum(1 for g in implemented if g["status"] == "PASS"),
            "fail": sum(1 for g in implemented if g["status"] == "FAIL"),
            "pending": sum(1 for g in gates.values() if g["status"] == "PENDING"),
            "all_gates_passed": all(g["status"] == "PASS" for g in gates.values()),
        },
    }


def _paragraph_ratio_outliers(
    source_pdf: str,
    output_pdf: str,
    *,
    source_toc_pages: Optional[set] = None,
    output_toc_pages: Optional[set] = None,
    lo_ratio: float = 0.45,
    hi_ratio: float = 2.60,
) -> List[Dict[str, Any]]:
    """Checks body-prose page/block word-ratio band (excluding TOC/blank pages) so severe truncation or bloat fails G2."""
    import pymupdf

    def words(pdf_path: str, toc: Optional[set]) -> int:
        blocks = body_blocks(pdf_path, config.HEADER_ZONE_FRAC, config.FOOTER_ZONE_FRAC, toc)
        return sum(len(text.split()) for text in blocks)

    src_words = words(source_pdf, source_toc_pages)
    out_words = words(output_pdf, output_toc_pages)
    if src_words < 10:
        return []
    ratio = out_words / float(src_words)
    if ratio < lo_ratio or ratio > hi_ratio:
        return [{"source_words": src_words, "output_words": out_words, "ratio": round(ratio, 3), "band": [lo_ratio, hi_ratio]}]
    return []


def g2_g3_alignment(
    source_pdf: str,
    output_pdf: str,
    embed_fn=None,
    toc_pages: Optional[set] = None,
    source_toc_pages: Optional[set] = None,
    target_lang: str = "hin",
):
    """Returns (G2, G3). PENDING (never PASS) when the embedder cannot load."""
    from . import align as al
    from .extract import body_text

    v_frags = visual_block_fragments(source_pdf, output_pdf, toc_pages=toc_pages, target_lang=target_lang)
    try:
        src = al.split_sentences_en(body_text(source_pdf, exclude_pages=source_toc_pages))
        tgt = al.split_sentences(body_text(output_pdf, exclude_pages=toc_pages), target_lang)
        res = al.align(src, tgt, embed_fn or al.labse_embed)
    except Exception as exc:  # model missing / offline: report, never pass silently
        why = f"alignment unavailable: {type(exc).__name__}: {exc}"
        g3_only = _result(
            "G3", "Fragments", "PASS" if not v_frags else "FAIL", len(v_frags),
            {"visual_orphans": v_frags[:15], "alignment_note": why},
        )
        return pending("G2", "Completeness", why), g3_only
    unal = res["unaligned_src"]
    outliers = _paragraph_ratio_outliers(
        source_pdf,
        output_pdf,
        source_toc_pages=source_toc_pages,
        output_toc_pages=toc_pages,
    )
    cos = [p["cos"] for p in res["pairs"]]
    lowest_pairs = sorted(
        [
            {
                "cos": p["cos"],
                "src": " ".join(src[k] for k in p["src"])[:110],
                "tgt": " ".join(tgt[k] for k in p["tgt"])[:110],
            }
            for p in res["pairs"]
        ],
        key=lambda x: x["cos"],
    )[:15]
    total_g2_issues = len(unal) + len(outliers)
    d2 = {
        "source_sentences": len(src),
        "target_sentences": len(tgt),
        "aligned_pairs": len(res["pairs"]),
        "weak_pairs_below_min_cosine": len(res.get("weak_pairs", [])),
        "min_cosine_used": al.ALIGN_MIN_COSINE,
        "cosine_mean": round(float(np.mean(cos)), 4) if cos else None,
        "unaligned_source_examples": [src[k][:90] for k in unal[:12]],
        "length_band_outliers": outliers,
        "lowest_cosine_pairs": lowest_pairs,
        "length_band": [0.45, 2.60],
    }
    g2 = _result("G2", "Completeness", "PASS" if total_g2_issues == 0 else "FAIL", total_g2_issues, d2)
    s_frags = al.fragments(src, tgt, res, target_lang)
    # Total fragments = visual page-level orphans (primary layout metric) or sentence-aligned fragments
    total_frags = max(len(v_frags), len(s_frags))
    g3 = _result(
        "G3",
        "Fragments",
        "PASS" if total_frags == 0 else "FAIL",
        total_frags,
        {
            "visual_orphans_count": len(v_frags),
            "visual_orphan_pages": sorted({f["page"] for f in v_frags}),
            "visual_orphans": v_frags[:15],
            "aligned_sentence_fragments_count": len(s_frags),
            "aligned_sentence_fragments": s_frags[:10],
        },
    )
    return g2, g3
