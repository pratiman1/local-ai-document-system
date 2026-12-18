"""
exporters/experimental_pdf_unicode_hardened.py
----------------------------------------------
Phase 4D Isolated Hardened Hybrid Indic PDF Unicode Integrity Prototype.

Completely isolated from production exporters (`pdf_reconstructor.py`,
`reportlab_pdf_exporter.py`, `indic_pdf_shaping.py`,
`experimental_multilingual_pdf_exporter.py`, `experimental_pdf_unicode_integrity.py`,
`block_preparer.py`, `PDFExportWorkerThread`, and UI modules).
Reuses Phase 4B.1 `indic_pdf_shaping.py` unmodified.

Key Hardening Improvements over Phase 4C:
1. Multi-page & multi-content-stream support (all pages, all streams, all BT..ET blocks).
2. Complex HTML resilience: script-filtered alignment (`deva`, `mlym`, `taml`, `telu`,
   `arab`, etc.) ignores inline Latin bold/italic/span splits, URLs, brackets, numerals,
   and currency runs while cross-validating every aligned run's font script!
3. Marked-content nesting safety: preserves existing `BMC`/`BDC`..`EMC` sequences,
   refuses double-wrapping inside existing `/ActualText` spans, and verifies balanced
   operators before and after mutation.
4. Hardened `/ToUnicode` CMap repair:
   - Never overwrites existing valid mappings.
   - Detects conflicting GID -> Unicode inferences across words/pages and fails closed.
   - Chunks `beginbfchar` blocks to <= 100 entries (Adobe Tech Note 5014).
   - Repairs odd-length supplementary hex entries into UTF-16BE surrogate pairs.
   - Independently validates CMap syntax before writing.
5. Atomic output writes (`<out>.tmp.pdf` -> `replace()`) with guaranteed temp cleanup
   and detailed phase timing telemetry (`render_seconds`, `unicode_postprocess_seconds`,
   `merge_save_seconds`).
"""

from __future__ import annotations

import gc
import html as html_lib
import io
import re
import tempfile
import time
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import pymupdf
import pypdf

from exporters.indic_pdf_shaping import (
    build_shaped_css,
    build_shaped_html,
    get_script_font_config,
    normalize_indic_text,
)

# Scripts requiring HarfBuzz GSUB/GPOS Unicode integrity recovery
INDIC_AND_RTL_BUCKETS = frozenset({
    "deva", "mlym", "taml", "telu", "arab",
    "beng", "gujr", "guru", "knda", "orya",
})

_BLOCK_HTML_TAGS = frozenset({
    "p", "div", "br", "li", "tr", "td", "th",
    "h1", "h2", "h3", "h4", "h5", "h6", "section", "article", "blockquote",
})


def encode_pdf_actualtext_hex(text: str) -> str:
    """ISO 32000-1 §14.9.4 UTF-16BE with BOM hex string encoding."""
    return "<FEFF" + text.encode("utf-16-be").hex().upper() + ">"


def encode_tounicode_utf16be_hex(text: str) -> str:
    """Adobe CMap UTF-16BE hex string encoding (handles BMP and supplementary surrogate pairs)."""
    return text.encode("utf-16-be").hex()


def classify_char_script(ch: str) -> str:
    """Classifies a Unicode character into a coarse script bucket matching MuPDF fonts."""
    cp = ord(ch)
    if ch.isspace():
        return "space"
    if 0x0900 <= cp <= 0x097F:
        return "deva"
    if 0x0980 <= cp <= 0x09FF:
        return "beng"
    if 0x0A00 <= cp <= 0x0A7F:
        return "guru"
    if 0x0A80 <= cp <= 0x0AFF:
        return "gujr"
    if 0x0B00 <= cp <= 0x0B7F:
        return "orya"
    if 0x0B80 <= cp <= 0x0BFF:
        return "taml"
    if 0x0C00 <= cp <= 0x0C7F:
        return "telu"
    if 0x0C80 <= cp <= 0x0CFF:
        return "knda"
    if 0x0D00 <= cp <= 0x0D7F:
        return "mlym"
    if (
        (0x0600 <= cp <= 0x06FF)
        or (0x0750 <= cp <= 0x077F)
        or (0x08A0 <= cp <= 0x08FF)
        or (0xFB50 <= cp <= 0xFDFF)
        or (0xFE70 <= cp <= 0xFEFF)
    ):
        return "arab"
    if cp in (0x200C, 0x200D):
        return "joiner"
    return "latin"


def classify_font_name_script(font_name: str) -> str:
    """Maps a MuPDF embedded Type0 font name to its script bucket."""
    fn = (font_name or "").lower()
    if "devanagari" in fn:
        return "deva"
    if "malayalam" in fn:
        return "mlym"
    if "tamil" in fn:
        return "taml"
    if "telugu" in fn:
        return "telu"
    if "urdu" in fn or "arabic" in fn or "nastaliq" in fn or "naskh" in fn:
        return "arab"
    if "bengali" in fn:
        return "beng"
    if "gujarati" in fn:
        return "gujr"
    if "gurmukhi" in fn:
        return "guru"
    if "kannada" in fn:
        return "knda"
    if "oriya" in fn or "odia" in fn:
        return "orya"
    return "latin"


class _HTMLTextExtractor(HTMLParser):
    """Extracts plain text from HTML fragments while inserting spaces at block boundaries."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: List[str] = []

    def handle_starttag(self, tag: str, attrs):
        if tag.lower() in _BLOCK_HTML_TAGS:
            self.parts.append(" ")

    def handle_endtag(self, tag: str):
        if tag.lower() in _BLOCK_HTML_TAGS:
            self.parts.append(" ")

    def handle_data(self, data: str):
        self.parts.append(data)

    def get_text(self) -> str:
        return "".join(self.parts)


def extract_plain_text_from_html_or_text(raw: str, *, is_html: bool = False) -> str:
    if not raw:
        return ""
    if is_html:
        parser = _HTMLTextExtractor()
        parser.feed(raw)
        parser.close()
        return normalize_indic_text(parser.get_text())
    return normalize_indic_text(raw)


def extract_source_indic_runs(raw: str, *, is_html: bool = False) -> List[Tuple[str, str]]:
    """
    Extracts ONLY non-Latin Indic/RTL script runs `(token_text, script_bucket)` in
    reading order. Completely immune to inline Latin `<b>`/`<i>`/`<span>` splits,
    brackets, punctuation, currency symbols, and URLs!
    """
    text = extract_plain_text_from_html_or_text(raw, is_html=is_html)
    runs: List[Tuple[str, str]] = []
    cur_chars: List[str] = []
    cur_bucket: Optional[str] = None

    for ch in text:
        b = classify_char_script(ch)
        if b == "joiner" and cur_bucket in INDIC_AND_RTL_BUCKETS:
            cur_chars.append(ch)
            continue
        if b in INDIC_AND_RTL_BUCKETS:
            if cur_bucket == b:
                cur_chars.append(ch)
            else:
                if cur_chars and cur_bucket in INDIC_AND_RTL_BUCKETS:
                    runs.append(("".join(cur_chars), cur_bucket))
                cur_chars = [ch]
                cur_bucket = b
        else:
            if cur_chars and cur_bucket in INDIC_AND_RTL_BUCKETS:
                runs.append(("".join(cur_chars), cur_bucket))
            cur_chars = []
            cur_bucket = None

    if cur_chars and cur_bucket in INDIC_AND_RTL_BUCKETS:
        runs.append(("".join(cur_chars), cur_bucket))
    return runs


# =========================================================================
# CMap Parsing, Surrogate Repair & Independent Syntax Validation
# =========================================================================

def parse_tounicode_cmap(cmap_str: str) -> Dict[str, str]:
    """Parses a ToUnicode CMap into lowercase 4-hex-digit `gid -> unicode_str`."""
    mapping: Dict[str, str] = {}

    def _decode_target(hx: str) -> str:
        clean = hx.strip()
        if len(clean) % 2 == 1:
            return chr(int(clean, 16))
        if len(clean) == 4:
            return chr(int(clean, 16))
        try:
            return bytes.fromhex(clean).decode("utf-16-be")
        except Exception:
            return chr(int(clean, 16))

    for blk in re.findall(r"beginbfchar\s*(.*?)\s*endbfchar", cmap_str, flags=re.DOTALL):
        for src, dst in re.findall(r"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>", blk):
            mapping[src.lower().zfill(4)] = _decode_target(dst)

    for blk in re.findall(r"beginbfrange\s*(.*?)\s*endbfrange", cmap_str, flags=re.DOTALL):
        for line in blk.splitlines():
            m = re.match(r"\s*<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>", line)
            if not m:
                continue
            start_gid = int(m.group(1), 16)
            end_gid = int(m.group(2), 16)
            base_cp = int(m.group(3), 16)
            for offset in range(end_gid - start_gid + 1):
                mapping[f"{start_gid + offset:04x}"] = chr(base_cp + offset)

    return mapping


def fix_tounicode_odd_hex_entries(cmap_str: str) -> Tuple[str, int]:
    """
    Repairs odd-length 5..8 hex digit supplementary codepoints (e.g. `<1133c>`)
    into valid UTF-16BE surrogate pairs (`<d804df3c>`).
    """
    fixed = 0

    def repl(m: re.Match) -> str:
        nonlocal fixed
        hx = m.group(1)
        if len(hx) % 2 == 0 and len(hx) >= 8:
            # Already an even-length multi-codepoint / surrogate-pair hex string; leave untouched!
            return m.group(0)
        cp = int(hx, 16)
        if cp > 0xFFFF:
            fixed += 1
            return "<" + chr(cp).encode("utf-16-be").hex() + ">"
        return "<" + f"{cp:04x}" + ">"

    repaired = re.sub(r"<([0-9A-Fa-f]{5,8})>", repl, cmap_str)
    return repaired, fixed


def validate_cmap_syntax(cmap_str: str) -> Tuple[bool, List[str]]:
    """
    Independently validates ToUnicode CMap structure per Adobe Tech Note 5014 & ISO 32000-1:
    - Contains `begincmap`, `endcmap`, `begincodespacerange`, `endcodespacerange`.
    - Balanced `beginbfchar`/`endbfchar` and `beginbfrange`/`endbfrange`.
    - Every `beginbfchar` block has <= 100 entries and matching declared count.
    - Every hex token inside bfchar/bfrange has even length (>= 4 and multiple of 4 for UTF-16BE).
    """
    errors: List[str] = []
    for required in ("begincmap", "endcmap", "begincodespacerange", "endcodespacerange"):
        if required not in cmap_str:
            errors.append(f"Missing required CMap keyword '{required}'.")

    bfchar_starts = re.findall(r"(\d+)\s+beginbfchar", cmap_str)
    bfchar_ends = re.findall(r"\bendbfchar\b", cmap_str)
    if len(bfchar_starts) != len(bfchar_ends):
        errors.append(f"Unbalanced beginbfchar ({len(bfchar_starts)}) vs endbfchar ({len(bfchar_ends)}).")

    for m in re.finditer(r"(\d+)\s+beginbfchar\s*(.*?)\s*endbfchar", cmap_str, flags=re.DOTALL):
        declared = int(m.group(1))
        entries = re.findall(r"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>", m.group(2))
        if declared > 100:
            errors.append(f"beginbfchar block declares {declared} entries (> 100 Adobe limit).")
        if declared != len(entries):
            errors.append(f"beginbfchar declared {declared} entries but found {len(entries)}.")
        for src, dst in entries:
            if len(src) % 2 != 0 or len(dst) % 2 != 0 or len(dst) % 4 != 0:
                errors.append(f"Invalid hex length in bfchar <{src}> <{dst}>.")

    for m in re.finditer(r"(\d+)\s+beginbfrange\s*(.*?)\s*endbfrange", cmap_str, flags=re.DOTALL):
        for hx in re.findall(r"<([0-9A-Fa-f]+)>", m.group(2)):
            if len(hx) % 2 != 0:
                errors.append(f"Odd-length hex string <{hx}> in bfrange.")

    return len(errors) == 0, errors


def build_chunked_bfchar_blocks(entries: Dict[str, str], max_per_block: int = 100) -> str:
    """Formats `gid -> unicode` entries into spec-compliant <= 100-entry `beginbfchar` blocks."""
    items = sorted(entries.items())
    blocks: List[str] = []
    for start in range(0, len(items), max_per_block):
        chunk = items[start : start + max_per_block]
        lines = [
            f"<{gid.lower().zfill(4)}> <{encode_tounicode_utf16be_hex(val)}>"
            for gid, val in chunk
        ]
        blocks.append(f"{len(chunk)} beginbfchar\n" + "\n".join(lines) + "\nendbfchar\n")
    return "".join(blocks)


# =========================================================================
# Content-Stream Tokenizing, Marked-Content Nesting Safety & Alignment
# =========================================================================

@dataclass
class _ParsedStreamOp:
    kind: str  # "raw", "indic_run", "other_run"
    font_res: str = ""
    script: str = "latin"
    lines: List[str] = field(default_factory=list)
    inside_existing_actualtext: bool = False


def _check_stream_syntax_safety(stream: str) -> Tuple[bool, List[str]]:
    """Checks basic BT/ET and BMC/BDC..EMC balance before mutating any PDF stream."""
    errors: List[str] = []
    bt_n = len(re.findall(r"(?<![/\w])BT(?![/\w])", stream))
    et_n = len(re.findall(r"(?<![/\w])ET(?![/\w])", stream))
    if bt_n != et_n:
        errors.append(f"Unbalanced BT ({bt_n}) vs ET ({et_n}) operators.")
    mc_open = len(re.findall(r"(?<![/\w])(?:BMC|BDC)(?![/\w])", stream))
    mc_close = len(re.findall(r"(?<![/\w])EMC(?![/\w])", stream))
    if mc_open != mc_close:
        errors.append(f"Unbalanced marked-content BMC/BDC ({mc_open}) vs EMC ({mc_close}).")
    return len(errors) == 0, errors


def _parse_stream_into_ops(
    stream: str,
    font_script_by_res: Dict[str, str],
    space_gids_by_res: Dict[str, Set[str]],
) -> List[_ParsedStreamOp]:
    """
    Parses a full PDF content stream (supporting multiple `BT ... ET` blocks and
    existing/nested `BMC`/`BDC`..`EMC` marked-content sequences) into ordered ops,
    isolating Indic/RTL word runs without altering any non-Indic commands.
    """
    ops: List[_ParsedStreamOp] = []
    in_bt = False
    mc_stack: List[bool] = []  # True if the marked-content entry carries /ActualText

    cur_font = ""
    cur_font_size = 12.0
    cur_lines: List[str] = []
    cur_has_tj = False
    cur_in_actualtext = False

    def _is_pure_space(lines: List[str], font_res: str) -> bool:
        tj_lines = [ln for ln in lines if ln.endswith("TJ") or ln.endswith("Tj")]
        if len(tj_lines) != 1:
            return False
        hexes = re.findall(r"<([0-9A-Fa-f]+)>", tj_lines[0])
        if len(hexes) == 1 and len(hexes[0]) == 4:
            return hexes[0].lower() in space_gids_by_res.get(font_res, {"0001"})
        return False

    def flush_bt_run():
        nonlocal cur_lines, cur_has_tj, cur_in_actualtext
        if not cur_lines:
            return
        script = font_script_by_res.get(cur_font, "latin")
        if cur_has_tj and script in INDIC_AND_RTL_BUCKETS and not _is_pure_space(cur_lines, cur_font):
            ops.append(
                _ParsedStreamOp(
                    kind="indic_run",
                    font_res=cur_font,
                    script=script,
                    lines=list(cur_lines),
                    inside_existing_actualtext=cur_in_actualtext,
                )
            )
        else:
            ops.append(_ParsedStreamOp(kind="other_run", font_res=cur_font, script=script, lines=list(cur_lines)))
        cur_lines = []
        cur_has_tj = False
        cur_in_actualtext = any(mc_stack)

    for raw_ln in stream.splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue

        # Track marked-content open/close anywhere (inside or outside BT..ET)
        is_mc_open = bool(re.search(r"(?<![/\w])(?:BMC|BDC)$", ln))
        is_mc_close = (ln == "EMC")

        if not in_bt:
            if ln == "BT":
                in_bt = True
                cur_in_actualtext = any(mc_stack)
                ops.append(_ParsedStreamOp(kind="raw", lines=[ln]))
                continue
            if is_mc_open:
                mc_stack.append("/ActualText" in ln)
            elif is_mc_close and mc_stack:
                mc_stack.pop()
            ops.append(_ParsedStreamOp(kind="raw", lines=[ln]))
            continue

        # Inside BT ... ET
        if ln == "ET":
            flush_bt_run()
            in_bt = False
            ops.append(_ParsedStreamOp(kind="raw", lines=[ln]))
            continue

        if is_mc_open:
            flush_bt_run()
            mc_stack.append("/ActualText" in ln)
            ops.append(_ParsedStreamOp(kind="raw", lines=[ln]))
            cur_in_actualtext = any(mc_stack)
            continue

        if is_mc_close:
            flush_bt_run()
            if mc_stack:
                mc_stack.pop()
            ops.append(_ParsedStreamOp(kind="raw", lines=[ln]))
            cur_in_actualtext = any(mc_stack)
            continue

        m_tf = re.match(r"^(/F\d+)\s+([\d.]+)\s+Tf$", ln)
        if m_tf:
            if cur_has_tj:
                flush_bt_run()
            cur_font = m_tf.group(1)
            cur_font_size = float(m_tf.group(2))
            cur_lines.append(ln)
            continue

        if ln.endswith(" Tm"):
            if cur_has_tj:
                flush_bt_run()
            cur_lines.append(ln)
            continue

        m_td = re.match(r"^([-+]?[\d.]+)\s+([-+]?[\d.]+)\s+Td$", ln)
        if m_td:
            dy = abs(float(m_td.group(2)))
            if dy >= max(6.0, 0.75 * cur_font_size) and cur_has_tj:
                flush_bt_run()
            cur_lines.append(ln)
            continue

        cur_lines.append(ln)
        if ln.endswith("TJ") or ln.endswith("Tj"):
            cur_has_tj = True

    if cur_lines:
        flush_bt_run()
    return ops


# =========================================================================
# Telemetry Dataclasses
# =========================================================================

@dataclass
class PageUnicodeHardeningReport:
    page_number: int
    content_stream_count: int
    source_indic_runs: int
    stream_indic_runs: int
    actualtext_spans_injected: int
    aligned: bool
    script_verified: bool
    bdc_emc_balanced: bool
    skipped_existing_actualtext: int = 0
    warnings: List[str] = field(default_factory=list)


@dataclass
class HardenedUnicodeReport:
    page_count: int
    pages_aligned: int
    pages_failed_closed: int
    total_actualtext_spans: int
    tounicode_odd_hex_repaired: int
    tounicode_bfchar_added: Dict[str, Dict[str, str]]
    tounicode_conflicts_rejected: List[Dict[str, Any]]
    tounicode_unresolvable_clusters: List[Dict[str, Any]]
    cmap_syntax_valid: bool
    elapsed_seconds: float
    page_reports: List[PageUnicodeHardeningReport] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


@dataclass
class HardenedOverlayExportReport:
    source_path: str
    output_path: str
    page_count: int
    render_seconds: float
    unicode_postprocess_seconds: float
    merge_save_seconds: float
    total_seconds: float
    output_bytes: int
    unique_font_xrefs: int
    total_page_font_refs: int
    font_reused: bool
    temp_dir_cleaned: bool
    unicode_report: HardenedUnicodeReport
    warnings: List[str] = field(default_factory=list)


# =========================================================================
# Core Hardened Multi-Page Hybrid Processor
# =========================================================================

def harden_pdf_unicode_integrity(
    input_pdf: Union[bytes, str, Path],
    page_sources: Dict[int, Union[str, Tuple[str, bool]]],
    *,
    output_pdf_path: Optional[Union[str, Path]] = None,
    enable_actualtext: bool = True,
    enable_tounicode: bool = True,
    explicit_gid_overrides: Optional[Dict[str, Dict[str, str]]] = None,
) -> Tuple[bytes, HardenedUnicodeReport]:
    """
    Applies hardened hybrid `/ActualText` + `/ToUnicode` repair across ALL pages and
    ALL content streams of a PDF.

    - `page_sources`: mapping of 1-indexed page number -> `text` or `(text_or_html, is_html)`.
    - Never corrupts unrelated pages, annotations, hyperlinks, bookmarks, metadata,
      images, vector graphics, or existing marked-content sequences.
    - Fails closed on stream syntax errors, alignment/script mismatches, or conflicting
      GID -> Unicode mappings.
    - When `output_pdf_path` is provided, writes atomically via `.tmp.pdf` -> `replace()`.
    """
    t0 = time.perf_counter()
    if isinstance(input_pdf, bytes):
        doc = pymupdf.open(stream=input_pdf, filetype="pdf")
    else:
        doc = pymupdf.open(str(input_pdf))

    page_reports: List[PageUnicodeHardeningReport] = []
    all_warnings: List[str] = []
    conflicts_rejected: List[Dict[str, Any]] = []
    unresolvable_clusters: List[Dict[str, Any]] = []
    total_odd_fixed = 0

    # Shared per-font-xref ToUnicode state across all pages (detects cross-page conflicts!)
    font_meta_by_xref: Dict[int, Dict[str, Any]] = {}
    candidate_bfchar_by_xref: Dict[int, Dict[str, str]] = {}
    conflicted_gids_by_xref: Dict[int, Set[str]] = {}

    try:
        # -----------------------------------------------------------------
        # 1. Inspect all Type0 font CMaps once across all pages
        # -----------------------------------------------------------------
        for p_idx in range(len(doc)):
            page = doc[p_idx]
            for f in page.get_fonts(full=True):
                fxref, fname = f[0], f[3]
                if fxref in font_meta_by_xref:
                    continue
                tu_key = doc.xref_get_key(fxref, "ToUnicode")
                if tu_key[0] != "xref":
                    font_meta_by_xref[fxref] = {
                        "name": fname,
                        "script": classify_font_name_script(fname),
                        "tu_xref": None,
                        "existing_cmap": {},
                        "repaired_tu": "",
                    }
                    continue
                tu_xref = int(tu_key[1].split()[0])
                raw_tu = doc.xref_stream(tu_xref).decode("latin1", errors="replace")
                repaired_tu, n_fixed = fix_tounicode_odd_hex_entries(raw_tu)
                total_odd_fixed += n_fixed
                existing_cmap = parse_tounicode_cmap(repaired_tu)
                font_meta_by_xref[fxref] = {
                    "name": fname,
                    "script": classify_font_name_script(fname),
                    "tu_xref": tu_xref,
                    "existing_cmap": existing_cmap,
                    "repaired_tu": repaired_tu,
                }

        # -----------------------------------------------------------------
        # 2. Process each page & every content stream on that page
        # -----------------------------------------------------------------
        for p_idx in range(len(doc)):
            p_num = p_idx + 1
            page = doc[p_idx]
            contents = page.get_contents()
            src_spec = page_sources.get(p_num)
            if src_spec is None:
                continue

            if isinstance(src_spec, tuple):
                raw_src, is_html = src_spec
            else:
                raw_src, is_html = src_spec, False

            src_indic_runs = extract_source_indic_runs(raw_src, is_html=is_html)

            # Build per-page resource-name -> font metadata maps
            font_script_by_res: Dict[str, str] = {}
            font_xref_by_res: Dict[str, int] = {}
            space_gids_by_res: Dict[str, Set[str]] = {}
            for f in page.get_fonts(full=True):
                fxref, res = f[0], "/" + f[4]
                meta = font_meta_by_xref.get(fxref)
                if not meta:
                    continue
                font_script_by_res[res] = meta["script"]
                font_xref_by_res[res] = fxref
                sp = {g for g, v in meta["existing_cmap"].items() if v == " "}
                space_gids_by_res[res] = sp or {"0001"}

            p_warnings: List[str] = []
            # Validate syntax of every content stream on the page BEFORE modifying any stream
            stream_texts: List[Tuple[int, str]] = []
            syntax_ok = True
            for cx in contents:
                st_txt = doc.xref_stream(cx).decode("latin1")
                ok, errs = _check_stream_syntax_safety(st_txt)
                if not ok:
                    syntax_ok = False
                    for e in errs:
                        p_warnings.append(f"Page {p_num} stream xref {cx}: {e}")
                stream_texts.append((cx, st_txt))

            if not syntax_ok:
                all_warnings.extend(p_warnings)
                page_reports.append(
                    PageUnicodeHardeningReport(
                        page_number=p_num,
                        content_stream_count=len(contents),
                        source_indic_runs=len(src_indic_runs),
                        stream_indic_runs=0,
                        actualtext_spans_injected=0,
                        aligned=False,
                        script_verified=False,
                        bdc_emc_balanced=False,
                        warnings=p_warnings,
                    )
                )
                continue

            # Parse all content streams on this page
            parsed_by_stream: List[Tuple[int, List[_ParsedStreamOp]]] = []
            all_indic_ops: List[_ParsedStreamOp] = []
            for cx, st_txt in stream_texts:
                ops = _parse_stream_into_ops(st_txt, font_script_by_res, space_gids_by_res)
                parsed_by_stream.append((cx, ops))
                for op in ops:
                    if op.kind == "indic_run":
                        all_indic_ops.append(op)

            # Strict fail-closed alignment + per-run script verification
            aligned = (len(all_indic_ops) == len(src_indic_runs))
            script_verified = aligned and all(
                op.script == src_bucket
                for op, (_, src_bucket) in zip(all_indic_ops, src_indic_runs)
            )

            if not aligned or not script_verified:
                msg = (
                    f"Page {p_num}: Indic run alignment failed closed "
                    f"(source={len(src_indic_runs)}, stream={len(all_indic_ops)}, "
                    f"script_verified={script_verified}); leaving streams untouched."
                )
                p_warnings.append(msg)
                all_warnings.append(msg)
                page_reports.append(
                    PageUnicodeHardeningReport(
                        page_number=p_num,
                        content_stream_count=len(contents),
                        source_indic_runs=len(src_indic_runs),
                        stream_indic_runs=len(all_indic_ops),
                        actualtext_spans_injected=0,
                        aligned=False,
                        script_verified=script_verified,
                        bdc_emc_balanced=True,
                        warnings=p_warnings,
                    )
                )
                continue

            # 2a. Infer unambiguous ToUnicode bfchar entries (with conflict detection)
            if enable_tounicode:
                for op, (tok_text, _bucket) in zip(all_indic_ops, src_indic_runs):
                    fxref = font_xref_by_res.get(op.font_res)
                    if fxref is None:
                        continue
                    meta = font_meta_by_xref[fxref]
                    existing_cmap = meta["existing_cmap"]
                    gids = [
                        h[i : i + 4].lower()
                        for ln in op.lines
                        if ln.endswith("TJ") or ln.endswith("Tj")
                        for h in re.findall(r"<([0-9A-Fa-f]+)>", ln)
                        for i in range(0, len(h), 4)
                    ]
                    unmapped = [g for g in gids if g not in existing_cmap]
                    if not unmapped:
                        continue

                    inferred_gid: Optional[str] = None
                    inferred_val: Optional[str] = None

                    if len(gids) == 1:
                        inferred_gid = gids[0]
                        inferred_val = tok_text
                    elif len(set(unmapped)) == 1 and len(unmapped) == 1:
                        u_idx = gids.index(unmapped[0])
                        prefix_u = "".join(existing_cmap[g] for g in gids[:u_idx])
                        suffix_u = "".join(existing_cmap[g] for g in gids[u_idx + 1 :])
                        if tok_text.startswith(prefix_u) and tok_text.endswith(suffix_u):
                            end_pos = len(tok_text) - len(suffix_u) if suffix_u else len(tok_text)
                            cand = tok_text[len(prefix_u) : end_pos]
                            if cand:
                                inferred_gid = unmapped[0]
                                inferred_val = cand
                            else:
                                unresolvable_clusters.append({
                                    "page": p_num, "word": tok_text, "reason": "empty_slice", "unmapped_gids": unmapped
                                })
                        else:
                            unresolvable_clusters.append({
                                "page": p_num, "word": tok_text, "reason": "reordered_glyph_sequence", "unmapped_gids": unmapped
                            })
                    else:
                        unresolvable_clusters.append({
                            "page": p_num, "word": tok_text, "reason": "multiple_unmapped_gids_in_cluster", "unmapped_gids": unmapped
                        })

                    if inferred_gid is not None and inferred_val is not None:
                        conf_set = conflicted_gids_by_xref.setdefault(fxref, set())
                        if inferred_gid in conf_set:
                            continue
                        cand_map = candidate_bfchar_by_xref.setdefault(fxref, {})
                        if inferred_gid in cand_map and cand_map[inferred_gid] != inferred_val:
                            # Conflict detected! Fail closed and drop ambiguous mapping
                            conflicts_rejected.append({
                                "font": meta["name"],
                                "gid": inferred_gid,
                                "existing_candidate": cand_map[inferred_gid],
                                "conflicting_candidate": inferred_val,
                                "word": tok_text,
                                "page": p_num,
                            })
                            del cand_map[inferred_gid]
                            conf_set.add(inferred_gid)
                        else:
                            cand_map[inferred_gid] = inferred_val

            # 2b. Inject /ActualText spans safely across all content streams of this page
            spans_injected = 0
            skipped_existing = 0
            page_balanced = True
            if enable_actualtext:
                run_cursor = 0
                for cx, ops in parsed_by_stream:
                    out_lines: List[str] = []
                    stream_changed = False
                    for op in ops:
                        block = "\n".join(op.lines)
                        if op.kind == "indic_run":
                            tok_text, _bucket = src_indic_runs[run_cursor]
                            run_cursor += 1
                            if op.inside_existing_actualtext:
                                # Do not nest /ActualText inside an existing /ActualText span
                                skipped_existing += 1
                                out_lines.append(block)
                            else:
                                at_hex = encode_pdf_actualtext_hex(tok_text)
                                out_lines.append(f"/Span << /ActualText {at_hex} >> BDC\n{block}\nEMC")
                                spans_injected += 1
                                stream_changed = True
                        else:
                            out_lines.append(block)

                    if stream_changed:
                        new_st = "\n".join(out_lines)
                        ok_after, errs_after = _check_stream_syntax_safety(new_st)
                        if not ok_after:
                            page_balanced = False
                            p_warnings.extend(errs_after)
                        else:
                            doc.update_stream(cx, new_st.encode("latin1"))

            all_warnings.extend(p_warnings)
            page_reports.append(
                PageUnicodeHardeningReport(
                    page_number=p_num,
                    content_stream_count=len(contents),
                    source_indic_runs=len(src_indic_runs),
                    stream_indic_runs=len(all_indic_ops),
                    actualtext_spans_injected=spans_injected,
                    aligned=True,
                    script_verified=True,
                    bdc_emc_balanced=page_balanced,
                    skipped_existing_actualtext=skipped_existing,
                    warnings=p_warnings,
                )
            )

        # -----------------------------------------------------------------
        # 3. Validate & apply explicit overrides (refusing existing-CMap conflicts)
        # -----------------------------------------------------------------
        if enable_tounicode and explicit_gid_overrides:
            for script_key, ov_map in explicit_gid_overrides.items():
                for fxref, meta in font_meta_by_xref.items():
                    if script_key not in meta["name"]:
                        continue
                    existing = meta["existing_cmap"]
                    conf_set = conflicted_gids_by_xref.setdefault(fxref, set())
                    cand_map = candidate_bfchar_by_xref.setdefault(fxref, {})
                    for raw_gid, val in ov_map.items():
                        gid = raw_gid.lower().zfill(4)
                        if gid in existing and existing[gid] != val:
                            conflicts_rejected.append({
                                "font": meta["name"],
                                "gid": gid,
                                "existing_cmap": existing[gid],
                                "conflicting_override": val,
                            })
                            conf_set.add(gid)
                            continue
                        if gid in cand_map and cand_map[gid] != val:
                            conflicts_rejected.append({
                                "font": meta["name"],
                                "gid": gid,
                                "existing_candidate": cand_map[gid],
                                "conflicting_override": val,
                            })
                            del cand_map[gid]
                            conf_set.add(gid)
                            continue
                        if gid not in existing and gid not in conf_set:
                            cand_map[gid] = val

        # -----------------------------------------------------------------
        # 4. Write validated ToUnicode CMaps back into Type0 fonts
        # -----------------------------------------------------------------
        cmap_all_valid = True
        added_summary: Dict[str, Dict[str, str]] = {}
        if enable_tounicode:
            for fxref, meta in font_meta_by_xref.items():
                tu_xref = meta["tu_xref"]
                if tu_xref is None:
                    continue
                extra = candidate_bfchar_by_xref.get(fxref, {})
                new_tu = meta["repaired_tu"]
                if extra:
                    bf_blocks = build_chunked_bfchar_blocks(extra, max_per_block=100)
                    new_tu = new_tu.replace("endcmap", bf_blocks + "endcmap")
                is_valid, cmap_errs = validate_cmap_syntax(new_tu)
                if not is_valid:
                    cmap_all_valid = False
                    all_warnings.extend(f"CMap validation failed for {meta['name']}: {e}" for e in cmap_errs)
                    continue
                doc.update_stream(tu_xref, new_tu.encode("latin1"))
                if extra:
                    added_summary[meta["name"]] = dict(extra)

        # Save to bytes / optional atomic output path
        out_bytes = doc.tobytes(garbage=3, deflate=True)
        out_page_count = len(doc)
    finally:
        doc.close()

    if output_pdf_path is not None:
        out_p = Path(output_pdf_path).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_p.with_suffix(".tmp.pdf")
        try:
            tmp_p.write_bytes(out_bytes)
            tmp_p.replace(out_p)
        except Exception:
            if tmp_p.exists():
                tmp_p.unlink()
            raise

    elapsed = time.perf_counter() - t0
    report = HardenedUnicodeReport(
        page_count=out_page_count,
        pages_aligned=sum(1 for r in page_reports if r.aligned),
        pages_failed_closed=sum(1 for r in page_reports if not r.aligned),
        total_actualtext_spans=sum(r.actualtext_spans_injected for r in page_reports),
        tounicode_odd_hex_repaired=total_odd_fixed,
        tounicode_bfchar_added=added_summary,
        tounicode_conflicts_rejected=conflicts_rejected,
        tounicode_unresolvable_clusters=unresolvable_clusters,
        cmap_syntax_valid=cmap_all_valid,
        elapsed_seconds=round(elapsed, 4),
        page_reports=page_reports,
        warnings=all_warnings,
    )
    return out_bytes, report


# =========================================================================
# Hardened Multi-Page Overlay Export (Overlay Hardening -> show_pdf_page)
# =========================================================================

def export_hardened_multipage_overlay(
    source_pdf_path: Union[str, Path],
    pages_spec: Dict[int, Sequence[Dict[str, Any]]],
    output_pdf_path: Union[str, Path],
    *,
    default_lang: str = "hin",
    enable_unicode_hardening: bool = True,
) -> HardenedOverlayExportReport:
    """
    Isolated Phase 4D multi-page overlay exporter that:
    1. Renders translated regions (plain text or complex HTML) via `Story` + `DocumentWriter`
       into a temporary overlay PDF.
    2. Applies hardened `/ActualText` + `/ToUnicode` repair ONLY to the clean overlay PDF
       (leaving all source PDF annotations, hyperlinks, bookmarks, metadata, vector graphics,
       images, and existing marked-content sequences completely untouched!).
    3. Selectively redacts translatable regions on the source PDF and stamps each hardened
       overlay page via `page.show_pdf_page(page.rect, overlay_doc, idx, overlay=True)`.
    4. Atomically writes to `output_pdf_path` and cleans all temporary directories.
    """
    t_total_0 = time.perf_counter()
    src_path = Path(source_pdf_path).resolve()
    out_path = Path(output_pdf_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_path.with_suffix(".tmp.pdf")

    src_doc = pymupdf.open(str(src_path))
    total_pages = len(src_doc)
    redactions_per_page: List[List[pymupdf.Rect]] = []
    overlay_sources_by_page: Dict[int, Tuple[str, bool]] = {}
    temp_dir_path: Optional[Path] = None

    try:
        with tempfile.TemporaryDirectory(prefix="phase4d_overlay_") as td:
            temp_dir_path = Path(td)
            raw_overlay_path = temp_dir_path / "overlay_raw.pdf"

            # ---- Phase 1: Render overlay via Story + DocumentWriter ----
            t_render_0 = time.perf_counter()
            writer = pymupdf.DocumentWriter(str(raw_overlay_path))
            try:
                for p_idx in range(total_pages):
                    p_num = p_idx + 1
                    src_page = src_doc[p_idx]
                    p_rect = pymupdf.Rect(src_page.rect)
                    regs = pages_spec.get(p_num) or []

                    dev = writer.begin_page(p_rect)
                    page_reds: List[pymupdf.Rect] = []
                    page_html_fragments: List[str] = []

                    for r in regs:
                        if not r.get("is_translatable", True):
                            continue
                        bbox = pymupdf.Rect(r["bbox"])
                        lang = str(r.get("lang_code", default_lang))
                        fs = float(r.get("font_size", 11.0))
                        cfg = get_script_font_config(lang)
                        css = build_shaped_css(cfg, font_size=fs, line_height=r.get("line_height"))

                        if "html" in r and r["html"]:
                            html_frag = str(r["html"])
                        else:
                            html_frag = build_shaped_html(str(r.get("translated_text", "")), cfg, paragraphs=True)

                        st = pymupdf.Story(html=html_frag, user_css=css)
                        st.place(bbox)
                        st.draw(dev)
                        page_reds.append(bbox)
                        page_html_fragments.append(html_frag)

                    writer.end_page()
                    redactions_per_page.append(page_reds)
                    if page_html_fragments:
                        overlay_sources_by_page[p_num] = (" ".join(page_html_fragments), True)
                writer.close()
            except Exception:
                try:
                    writer.close()
                except Exception as _sup_exc:
                    from services.runtime_incident_store import record_runtime_incident as _rec_inc
                    _rec_inc("exporters.experimental_pdf_unicode_hardened", "line_994", _sup_exc, severity="debug")
                raise
            render_sec = time.perf_counter() - t_render_0

            # ---- Phase 2: Hardened Unicode Post-Processing on Overlay PDF ----
            t_uni_0 = time.perf_counter()
            raw_overlay_bytes = raw_overlay_path.read_bytes()
            if enable_unicode_hardening and overlay_sources_by_page:
                hardened_overlay_bytes, uni_report = harden_pdf_unicode_integrity(
                    raw_overlay_bytes,
                    overlay_sources_by_page,
                )
            else:
                hardened_overlay_bytes = raw_overlay_bytes
                uni_report = HardenedUnicodeReport(
                    page_count=total_pages,
                    pages_aligned=0,
                    pages_failed_closed=0,
                    total_actualtext_spans=0,
                    tounicode_odd_hex_repaired=0,
                    tounicode_bfchar_added={},
                    tounicode_conflicts_rejected=[],
                    tounicode_unresolvable_clusters=[],
                    cmap_syntax_valid=True,
                    elapsed_seconds=0.0,
                )
            uni_sec = time.perf_counter() - t_uni_0

            # ---- Phase 3: Selective Redaction + show_pdf_page Merge + Atomic Save ----
            t_merge_0 = time.perf_counter()
            ov_doc = pymupdf.open(stream=hardened_overlay_bytes, filetype="pdf")
            try:
                for p_idx in range(total_pages):
                    page = src_doc[p_idx]
                    reds = redactions_per_page[p_idx]
                    if reds:
                        for r_rect in reds:
                            page.add_redact_annot(r_rect, fill=None)
                        page.apply_redactions(
                            images=pymupdf.PDF_REDACT_IMAGE_NONE,
                            graphics=False,
                        )
                        page.show_pdf_page(page.rect, ov_doc, p_idx, overlay=True)
                    if (p_idx + 1) % 25 == 0:
                        gc.collect()
                src_doc.save(str(tmp_out), garbage=3, deflate=True)
            finally:
                ov_doc.close()
                src_doc.close()
                src_doc = None  # type: ignore[assignment]
            merge_sec = time.perf_counter() - t_merge_0

        tmp_out.replace(out_path)
    except Exception:
        if src_doc is not None:
            try:
                src_doc.close()
            except Exception as _sup_exc:
                from services.runtime_incident_store import record_runtime_incident as _rec_inc
                _rec_inc("exporters.experimental_pdf_unicode_hardened", "line_1052", _sup_exc, severity="debug")
        if tmp_out.exists():
            tmp_out.unlink()
        raise

    total_sec = time.perf_counter() - t_total_0
    temp_cleaned = (temp_dir_path is not None and not temp_dir_path.exists())

    unique_xrefs = set()
    total_refs = 0
    vdoc = pymupdf.open(str(out_path))
    try:
        out_pages = len(vdoc)
        for pg in vdoc:
            for f in pg.get_fonts(full=True):
                unique_xrefs.add(f[0])
                total_refs += 1
    finally:
        vdoc.close()

    return HardenedOverlayExportReport(
        source_path=str(src_path),
        output_path=str(out_path),
        page_count=out_pages,
        render_seconds=round(render_sec, 4),
        unicode_postprocess_seconds=round(uni_sec, 4),
        merge_save_seconds=round(merge_sec, 4),
        total_seconds=round(total_sec, 4),
        output_bytes=out_path.stat().st_size,
        unique_font_xrefs=len(unique_xrefs),
        total_page_font_refs=total_refs,
        font_reused=(out_pages > 1 and total_refs > 0 and len(unique_xrefs) < total_refs),
        temp_dir_cleaned=temp_cleaned,
        unicode_report=uni_report,
        warnings=list(uni_report.warnings),
    )


def extract_page_all_engines(pdf_path_or_bytes: Union[bytes, str, Path], page_index: int = 0) -> Dict[str, str]:
    """Extracts text from `page_index` independently using PDFium/QtPdf, PyMuPDF, and pypdf."""
    raw = (
        pdf_path_or_bytes
        if isinstance(pdf_path_or_bytes, bytes)
        else Path(pdf_path_or_bytes).read_bytes()
    )
    out: Dict[str, str] = {}

    d = pymupdf.open(stream=raw, filetype="pdf")
    try:
        out["pymupdf"] = d[page_index].get_text("text")
    finally:
        d.close()

    rd = pypdf.PdfReader(io.BytesIO(raw))
    out["pypdf"] = rd.pages[page_index].extract_text() or ""

    try:
        from PySide6.QtCore import QBuffer, QIODevice
        from PySide6.QtPdf import QPdfDocument
        from PySide6.QtWidgets import QApplication

        _app = QApplication.instance() or QApplication(["-platform", "offscreen"])
        buf = QBuffer()
        buf.setData(raw)
        buf.open(QIODevice.ReadOnly)
        qdoc = QPdfDocument()
        qdoc.load(buf)
        out["pdfium"] = qdoc.getAllText(page_index).text()
        qdoc.close()
    except Exception:
        out["pdfium"] = ""

    return out
