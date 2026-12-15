"""
exporters/experimental_pdf_unicode_integrity.py
-----------------------------------------------
Phase 4C Isolated Research Prototype — Indic PDF Unicode Integrity & Searchability.

Completely isolated from production exporters (`pdf_reconstructor.py`,
`reportlab_pdf_exporter.py`, `indic_pdf_shaping.py`,
`experimental_multilingual_pdf_exporter.py`, UI panels, and worker threads).
Reuses `exporters/indic_pdf_shaping.py` unmodified.

Implements and compares two PDF-spec (ISO 32000-1) Unicode integrity mechanisms
on HarfBuzz-shaped MuPDF `Story` + `DocumentWriter` PDFs:

1. Experiment A (`/ActualText` — ISO 32000-1 §14.9.4):
   - Injects valid `/Span << /ActualText <FEFF...> >> BDC ... EMC` marked-content
     sequences around Indic/RTL runs in the PDF content stream using deterministic
     script-run alignment with fail-closed count verification.
   - Preserves visual rendering 100% pixel-identically.

2. Experiment B (`/ToUnicode` CMap — ISO 32000-1 §9.10.3):
   - Parses Type0 font `/ToUnicode` CMaps, repairs MuPDF's odd-length 5-hex-digit
     supplementary codepoints into valid UTF-16BE surrogate pairs, and injects
     `beginbfchar` entries for single-unmapped-GID ligature/variant clusters.
   - Explicitly tracks and reports clusters that `/ToUnicode` alone cannot
     represent accurately (reordered matras/rephs, multi-glyph split vowels,
     multi-unmapped-GID clusters).

3. Hybrid (`ActualText` + `ToUnicode` repair):
   - Combines both layers so `/ActualText`-capable viewers (PDFium/Chrome/QtPdf)
     extract exact NFC Unicode while `/ActualText`-unaware tools (`pypdf`) get
     repaired `ToUnicode` CMap fallbacks.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import pymupdf
import pypdf

from exporters.indic_pdf_shaping import (
    build_shaped_css,
    build_shaped_html,
    get_script_font_config,
    normalize_indic_text,
)


def encode_pdf_actualtext_hex(text: str) -> str:
    """Encodes a Unicode string as an ISO 32000-1 UTF-16BE hex string with BOM."""
    return "<FEFF" + text.encode("utf-16-be").hex().upper() + ">"


def _char_script_bucket(ch: str) -> str:
    """
    Buckets characters into coarse script groups matching MuPDF Story font switches:
    Latin/ASCII, Devanagari, Malayalam, Tamil, Telugu, Arabic/Urdu, Currency/Other.
    """
    cp = ord(ch)
    if ch.isspace():
        return "space"
    if 0x0900 <= cp <= 0x097F:
        return "deva"
    if 0x0D00 <= cp <= 0x0D7F:
        return "mlym"
    if 0x0B80 <= cp <= 0x0BFF:
        return "taml"
    if 0x0C00 <= cp <= 0x0C7F:
        return "telu"
    if (0x0600 <= cp <= 0x06FF) or (0x0750 <= cp <= 0x077F) or (0xFB50 <= cp <= 0xFDFF) or (0xFE70 <= cp <= 0xFEFF):
        return "arab"
    if cp in (0x200C, 0x200D):  # ZWJ/ZWNJ stay attached to previous Indic bucket
        return "joiner"
    if cp == 0x20B9:  # ₹ rendered by Noto Serif Regular (separate font from Nimbus Sans)
        return "rupee"
    if cp <= 0x024F or (0x2000 <= cp <= 0x206F):
        return "latin"
    return "other"


def tokenize_script_runs(text: str) -> List[Tuple[str, str]]:
    """
    Splits normalized text into non-whitespace `(token_text, script_bucket)` runs
    aligned with MuPDF Story's font-run emission boundaries.
    """
    norm = normalize_indic_text(text)
    runs: List[Tuple[str, str]] = []
    cur_chars: List[str] = []
    cur_bucket: Optional[str] = None

    for ch in norm:
        b = _char_script_bucket(ch)
        if b == "space":
            if cur_chars and cur_bucket is not None:
                runs.append(("".join(cur_chars), cur_bucket))
                cur_chars = []
                cur_bucket = None
            continue
        if b == "joiner" and cur_bucket is not None:
            cur_chars.append(ch)
            continue
        if cur_bucket is None or b == cur_bucket:
            cur_chars.append(ch)
            cur_bucket = b
        else:
            runs.append(("".join(cur_chars), cur_bucket))
            cur_chars = [ch]
            cur_bucket = b

    if cur_chars and cur_bucket is not None:
        runs.append(("".join(cur_chars), cur_bucket))
    return runs


@dataclass
class _StreamRun:
    font_name: str
    lines: List[str]
    is_space: bool


def _parse_bt_runs(bt_body: str, space_gids_by_font: Dict[str, set]) -> List[_StreamRun]:
    """
    Parses the body of a PDF `BT ... ET` block produced by MuPDF Story into
    sequential word/script runs, keeping intra-word GPOS `Td` adjustments
    (including Nastaliq Urdu diagonal cascades where |dy| can reach ~4-5pt)
    attached to their parent word run while splitting on `/Fn sz Tf`, `Tm`, or
    actual line-wrap `Td` (|dy| >= 0.75 * font_size).
    """
    runs: List[_StreamRun] = []
    cur_font = ""
    cur_font_size = 12.0
    cur_lines: List[str] = []
    has_tj_in_cur = False

    def flush():
        nonlocal cur_lines, has_tj_in_cur
        if not cur_lines:
            return
        # Determine if this run is purely a space glyph (e.g. [<0001>]TJ in Nimbus Sans)
        tj_lines = [ln.strip() for ln in cur_lines if ln.strip().endswith("TJ") or ln.strip().endswith("Tj")]
        is_space = False
        if len(tj_lines) == 1:
            hex_tokens = re.findall(r"<([0-9A-Fa-f]+)>", tj_lines[0])
            if len(hex_tokens) == 1 and len(hex_tokens[0]) == 4:
                gid = hex_tokens[0].lower()
                if gid in space_gids_by_font.get(cur_font, {"0001"}):
                    is_space = True
        runs.append(_StreamRun(font_name=cur_font, lines=list(cur_lines), is_space=is_space))
        cur_lines = []
        has_tj_in_cur = False

    for raw_ln in bt_body.splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        m_tf = re.match(r"^(/F\d+)\s+([\d.]+)\s+Tf$", ln)
        if m_tf:
            if has_tj_in_cur:
                flush()
            cur_font = m_tf.group(1)
            cur_font_size = float(m_tf.group(2))
            cur_lines.append(ln)
            continue
        if ln.endswith(" Tm"):
            if has_tj_in_cur:
                flush()
            cur_lines.append(ln)
            continue
        m_td = re.match(r"^([-+]?[\d.]+)\s+([-+]?[\d.]+)\s+Td$", ln)
        if m_td:
            dy = abs(float(m_td.group(2)))
            # Real line-wrap Td has |dy| >= ~0.75 * font_size; Nastaliq / Devanagari GPOS shifts are smaller
            if dy >= max(6.0, 0.75 * cur_font_size) and has_tj_in_cur:
                flush()
            cur_lines.append(ln)
            continue
        cur_lines.append(ln)
        if ln.endswith("TJ") or ln.endswith("Tj"):
            has_tj_in_cur = True

    flush()
    return runs


def parse_tounicode_cmap(cmap_str: str) -> Dict[str, str]:
    """Parses a PDF ToUnicode CMap stream into lowercase 4-hex-digit `gid -> unicode_str`."""
    mapping: Dict[str, str] = {}

    def _decode_hex_unicode(hx: str) -> str:
        hx_clean = hx.strip()
        if len(hx_clean) % 2 == 1:
            # Handle MuPDF's odd-length supplementary hex entries (e.g. '1133c')
            return chr(int(hx_clean, 16))
        if len(hx_clean) == 4:
            return chr(int(hx_clean, 16))
        try:
            return bytes.fromhex(hx_clean).decode("utf-16-be")
        except Exception:
            return chr(int(hx_clean, 16))

    for blk in re.findall(r"beginbfchar\s*(.*?)\s*endbfchar", cmap_str, flags=re.DOTALL):
        for src, dst in re.findall(r"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>", blk):
            mapping[src.lower().zfill(4)] = _decode_hex_unicode(dst)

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
    Repairs MuPDF's odd-length 5-to-8 hex digit supplementary codepoints (e.g. `<1133c>`)
    into ISO 32000-1 compliant UTF-16BE surrogate-pair hex strings (`<d804df3c>`).
    """
    fixed_count = 0

    def repl(m: re.Match) -> str:
        nonlocal fixed_count
        hx = m.group(1)
        cp = int(hx, 16)
        if cp > 0xFFFF:
            fixed_count += 1
            return "<" + chr(cp).encode("utf-16-be").hex() + ">"
        return "<" + f"{cp:04x}" + ">"

    repaired = re.sub(r"<([0-9A-Fa-f]{5,8})>", repl, cmap_str)
    return repaired, fixed_count


def _detect_space_gids(doc: pymupdf.Document, page: pymupdf.Page) -> Dict[str, set]:
    space_gids: Dict[str, set] = {}
    for f in page.get_fonts(full=True):
        xref, res_name = f[0], "/" + f[4]
        tu = doc.xref_get_key(xref, "ToUnicode")
        gids = set()
        if tu[0] == "xref":
            tu_xref = int(tu[1].split()[0])
            cmap = parse_tounicode_cmap(doc.xref_stream(tu_xref).decode("latin1", errors="replace"))
            for gid, val in cmap.items():
                if val == " ":
                    gids.add(gid)
        if not gids:
            gids.add("0001")
        space_gids[res_name] = gids
    return space_gids


@dataclass
class ActualTextResult:
    pdf_bytes: bytes
    spans_injected: int
    source_runs: int
    stream_non_space_runs: int
    aligned: bool
    bdc_emc_balanced: bool
    warnings: List[str] = field(default_factory=list)


@dataclass
class ToUnicodeResult:
    pdf_bytes: bytes
    odd_hex_repaired: int
    bfchar_entries_added: Dict[str, Dict[str, str]]
    unresolvable_clusters: List[Dict[str, Any]]
    warnings: List[str] = field(default_factory=list)


def render_baseline_story_pdf(
    text: str,
    *,
    lang_code: str = "hin",
    width: float = 540.0,
    height: float = 280.0,
    font_size: float = 14.0,
) -> bytes:
    """Renders normalized synthetic text via MuPDF Story + DocumentWriter (baseline)."""
    cfg = get_script_font_config(lang_code)
    css = build_shaped_css(cfg, font_size=font_size, line_height=1.45)
    html = build_shaped_html(text, cfg, paragraphs=True)
    buf = io.BytesIO()
    wr = pymupdf.DocumentWriter(buf)
    dev = wr.begin_page(pymupdf.Rect(0, 0, width, height))
    st = pymupdf.Story(html=html, user_css=css)
    st.place(pymupdf.Rect(20, 20, width - 20, height - 20))
    st.draw(dev)
    wr.end_page()
    wr.close()
    return buf.getvalue()


def apply_actualtext_experiment(
    pdf_bytes: bytes,
    source_text: str,
    *,
    wrap_non_indic: bool = False,
) -> ActualTextResult:
    """
    Experiment A: Injects ISO 32000-1 §14.9.4 `/Span << /ActualText <FEFF...> >> BDC ... EMC`
    marked-content sequences around Indic/RTL runs in a MuPDF Story PDF content stream.
    Fails closed (returns unmodified PDF with `aligned=False`) if run counts mismatch.
    """
    src_runs = tokenize_script_runs(source_text)
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    warnings: List[str] = []
    try:
        page = doc[0]
        contents = page.get_contents()
        if not contents:
            return ActualTextResult(pdf_bytes, 0, len(src_runs), 0, False, True, ["No content stream."])
        cx = contents[0]
        stream = doc.xref_stream(cx).decode("latin1")
        bt_m = re.search(r"(BT\s+)(.*?)(\s+ET)", stream, flags=re.DOTALL)
        if not bt_m:
            return ActualTextResult(pdf_bytes, 0, len(src_runs), 0, False, True, ["No BT..ET block found."])

        space_gids = _detect_space_gids(doc, page)
        parsed_runs = _parse_bt_runs(bt_m.group(2), space_gids)
        non_space_runs = [r for r in parsed_runs if not r.is_space]

        if len(non_space_runs) != len(src_runs):
            warnings.append(
                f"Run count mismatch (source={len(src_runs)} vs stream={len(non_space_runs)}); "
                "refusing misaligned ActualText injection."
            )
            return ActualTextResult(
                pdf_bytes=pdf_bytes,
                spans_injected=0,
                source_runs=len(src_runs),
                stream_non_space_runs=len(non_space_runs),
                aligned=False,
                bdc_emc_balanced=True,
                warnings=warnings,
            )

        out_parts: List[str] = []
        src_idx = 0
        spans_injected = 0

        for srun in parsed_runs:
            block_txt = "\n".join(srun.lines)
            if srun.is_space:
                out_parts.append(block_txt)
                continue
            token_text, bucket = src_runs[src_idx]
            src_idx += 1
            should_wrap = wrap_non_indic or (bucket in ("deva", "mlym", "taml", "telu", "arab"))
            if should_wrap:
                at_hex = encode_pdf_actualtext_hex(token_text)
                out_parts.append(f"/Span << /ActualText {at_hex} >> BDC\n{block_txt}\nEMC")
                spans_injected += 1
            else:
                out_parts.append(block_txt)

        new_stream = stream[: bt_m.start(2)] + "\n".join(out_parts) + stream[bt_m.end(2) :]
        bdc_count = len(re.findall(r"\bBDC\b", new_stream))
        emc_count = len(re.findall(r"\bEMC\b", new_stream))
        balanced = (bdc_count == emc_count == spans_injected)

        doc.update_stream(cx, new_stream.encode("latin1"))
        out_bytes = doc.tobytes()
        return ActualTextResult(
            pdf_bytes=out_bytes,
            spans_injected=spans_injected,
            source_runs=len(src_runs),
            stream_non_space_runs=len(non_space_runs),
            aligned=True,
            bdc_emc_balanced=balanced,
            warnings=warnings,
        )
    finally:
        doc.close()


def apply_tounicode_experiment(
    pdf_bytes: bytes,
    source_text: str,
    *,
    explicit_gid_overrides: Optional[Dict[str, Dict[str, str]]] = None,
) -> ToUnicodeResult:
    """
    Experiment B: Repairs MuPDF's odd-length ToUnicode CMap hex entries and
    automatically infers unambiguous single-unmapped-GID `beginbfchar` mappings
    from aligned source runs (plus optional explicit overrides for testing 1-to-N
    vs multi-unmapped-GID limits).

    Explicitly records clusters that `/ToUnicode` alone cannot map reliably
    (e.g. multiple distinct unmapped GIDs inside one word, split vowels, or
    reordered matras).
    """
    src_runs = tokenize_script_runs(source_text)
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    warnings: List[str] = []
    unresolvable: List[Dict[str, Any]] = []
    added_by_font: Dict[str, Dict[str, str]] = {}
    total_odd_fixed = 0

    try:
        page = doc[0]
        font_info_by_res: Dict[str, Tuple[int, str, int, Dict[str, str], str]] = {}
        for f in page.get_fonts(full=True):
            fxref, fname, res_name = f[0], f[3], "/" + f[4]
            tu_key = doc.xref_get_key(fxref, "ToUnicode")
            if tu_key[0] != "xref":
                continue
            tu_xref = int(tu_key[1].split()[0])
            raw_tu = doc.xref_stream(tu_xref).decode("latin1", errors="replace")
            repaired_tu, n_fixed = fix_tounicode_odd_hex_entries(raw_tu)
            total_odd_fixed += n_fixed
            cmap = parse_tounicode_cmap(repaired_tu)
            font_info_by_res[res_name] = (fxref, fname, tu_xref, cmap, repaired_tu)

        space_gids = {
            res: {gid for gid, val in info[3].items() if val == " "} or {"0001"}
            for res, info in font_info_by_res.items()
        }

        cx = page.get_contents()[0]
        stream = doc.xref_stream(cx).decode("latin1")
        bt_m = re.search(r"(BT\s+)(.*?)(\s+ET)", stream, flags=re.DOTALL)
        if bt_m:
            parsed_runs = _parse_bt_runs(bt_m.group(2), space_gids)
            non_space = [r for r in parsed_runs if not r.is_space]
            if len(non_space) == len(src_runs):
                for srun, (tok_text, bucket) in zip(non_space, src_runs):
                    if bucket not in ("deva", "mlym", "taml", "telu", "arab"):
                        continue
                    finfo = font_info_by_res.get(srun.font_name)
                    if not finfo:
                        continue
                    _, fname, _, cmap, _ = finfo
                    gids = [
                        h[i : i + 4].lower()
                        for ln in srun.lines
                        if ln.endswith("TJ") or ln.endswith("Tj")
                        for h in re.findall(r"<([0-9A-Fa-f]+)>", ln)
                        for i in range(0, len(h), 4)
                    ]
                    unmapped = [g for g in gids if g not in cmap]
                    if not unmapped:
                        continue
                    if len(gids) == 1:
                        # 1-glyph -> N-codepoints ligature (e.g. क्ष, ஸ்ரீ, కి, కీ)
                        added_by_font.setdefault(fname, {})[gids[0]] = tok_text
                    elif len(set(unmapped)) == 1 and len(unmapped) == 1:
                        # Exactly 1 unmapped GID inside the word; infer its substring by prefix/suffix match
                        u_idx = gids.index(unmapped[0])
                        prefix_u = "".join(cmap[g] for g in gids[:u_idx])
                        suffix_u = "".join(cmap[g] for g in gids[u_idx + 1 :])
                        if tok_text.startswith(prefix_u) and tok_text.endswith(suffix_u):
                            end_pos = len(tok_text) - len(suffix_u) if suffix_u else len(tok_text)
                            inferred = tok_text[len(prefix_u) : end_pos]
                            if inferred:
                                added_by_font.setdefault(fname, {})[unmapped[0]] = inferred
                            else:
                                unresolvable.append({"word": tok_text, "reason": "empty_inferred_slice", "unmapped_gids": unmapped})
                        else:
                            # Happens when HarfBuzz reorders glyph order relative to logical Unicode
                            unresolvable.append({"word": tok_text, "reason": "reordered_glyph_sequence", "unmapped_gids": unmapped})
                    else:
                        unresolvable.append({
                            "word": tok_text,
                            "reason": "multiple_unmapped_gids_in_cluster",
                            "unmapped_gids": unmapped,
                        })

        # Merge optional explicit overrides (used to test multi-GID ToUnicode upper bound)
        if explicit_gid_overrides:
            for script_key, ov_map in explicit_gid_overrides.items():
                for _, (_, fname, _, _, _) in font_info_by_res.items():
                    if script_key in fname:
                        added_by_font.setdefault(fname, {}).update(ov_map)

        # Write updated ToUnicode streams back into PDF
        for _, (_, fname, tu_xref, _, repaired_tu) in font_info_by_res.items():
            extra = added_by_font.get(fname, {})
            new_tu = repaired_tu
            if extra:
                entries = "\n".join(
                    f"<{gid.lower().zfill(4)}> <{txt.encode('utf-16-be').hex()}>"
                    for gid, txt in sorted(extra.items())
                )
                bf_block = f"{len(extra)} beginbfchar\n{entries}\nendbfchar\n"
                new_tu = new_tu.replace("endcmap", bf_block + "endcmap")
            doc.update_stream(tu_xref, new_tu.encode("latin1"))

        return ToUnicodeResult(
            pdf_bytes=doc.tobytes(),
            odd_hex_repaired=total_odd_fixed,
            bfchar_entries_added=added_by_font,
            unresolvable_clusters=unresolvable,
            warnings=warnings,
        )
    finally:
        doc.close()


def apply_hybrid_unicode_integrity(
    pdf_bytes: bytes,
    source_text: str,
    *,
    explicit_gid_overrides: Optional[Dict[str, Dict[str, str]]] = None,
) -> Tuple[bytes, ActualTextResult, ToUnicodeResult]:
    """
    Hybrid Prototype: Applies Experiment B (ToUnicode CMap surrogate repair + unambiguous
    bfchar ligature entries) followed by Experiment A (ISO 32000-1 /ActualText word spans).
    """
    tu_res = apply_tounicode_experiment(
        pdf_bytes,
        source_text,
        explicit_gid_overrides=explicit_gid_overrides,
    )
    at_res = apply_actualtext_experiment(tu_res.pdf_bytes, source_text)
    return at_res.pdf_bytes, at_res, tu_res


def extract_with_all_local_engines(pdf_bytes: bytes) -> Dict[str, str]:
    """
    Extracts page 0 text independently using three local PDF engines:
    - `pymupdf`: MuPDF 1.28.6 `page.get_text('text')`
    - `pypdf`: pypdf 7.2.0 `PdfReader.pages[0].extract_text()`
    - `pdfium`: Chrome/Qt PDFium (`PySide6.QtPdf.QPdfDocument.getAllText(0)`) if available
    """
    out: Dict[str, str] = {}

    d = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    try:
        out["pymupdf"] = d[0].get_text("text")
    finally:
        d.close()

    rd = pypdf.PdfReader(io.BytesIO(pdf_bytes))
    out["pypdf"] = rd.pages[0].extract_text() or ""

    try:
        from PySide6.QtCore import QBuffer, QIODevice
        from PySide6.QtPdf import QPdfDocument
        from PySide6.QtWidgets import QApplication

        _app = QApplication.instance() or QApplication(["-platform", "offscreen"])
        buf = QBuffer()
        buf.setData(pdf_bytes)
        buf.open(QIODevice.ReadOnly)
        qdoc = QPdfDocument()
        qdoc.load(buf)
        out["pdfium"] = qdoc.getAllText(0).text()
        qdoc.close()
    except Exception:
        out["pdfium"] = ""

    return out
