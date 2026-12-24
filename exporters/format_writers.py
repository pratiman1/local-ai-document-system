"""
exporters/format_writers.py
---------------------------
Zero-dependency output writers (`DOCX`, `XLSX`, `PDF`, `HTML`, `TXT`, `MD`) operating on
canonical structured pages from `services.document_model.build_structured_pages()`.

Guarantees:
- Uses ONLY Python stdlib (`zipfile`, `xml.sax.saxutils`, `html`, `io`) + `pymupdf` (for PDF).
  Never requires `python-docx` or `openpyxl` to be installed.
- DOCX: real OOXML with `w:ind` (firstLine & left indent), `w:spacing`, `w:jc` (left/right/
  center/both), `w:bidi` + complex-script fonts for Urdu/Arabic, Indic Unicode fonts, page
  size/margins, page breaks, inline embedded images, and optional headers/footers.
- XLSX: valid OOXML workbook with a frozen header `Book` sheet (`Page`, `Para #`, `Original`,
  `Translated`) with wrapped text and readable column widths.
- PDF (reflowed cross-format): HarfBuzz-shaped MuPDF `insert_htmlbox` with `text-indent`,
  `text-align: justify`, RTL support, embedded images, headers/footers, and page numbers.
- HTML / TXT / MD: preserves headings, paragraph spacing, indents, lists, and RTL direction.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import base64
import html as html_lib
import io
import re
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from xml.sax.saxutils import escape as xml_escape

import pymupdf

from exporters.layout_math import resolve_script_font_path, with_visible_full_stops
from services.document_model import build_structured_pages, is_rtl, split_paragraph_texts

SUPPORTED_OUTPUT_FORMATS: Tuple[str, ...] = ("pdf", "docx", "xlsx", "html", "txt", "md")

_DOCX_FONT_BY_LANG: Dict[str, str] = {
    "hin": "Noto Sans Devanagari",
    "mar": "Noto Sans Devanagari",
    "nep": "Noto Sans Devanagari",
    "san": "Noto Sans Devanagari",
    "ben": "Noto Sans Bengali",
    "asm": "Noto Sans Bengali",
    "tam": "Noto Sans Tamil",
    "tel": "Noto Sans Telugu",
    "mal": "Noto Sans Malayalam",
    "kan": "Noto Sans Kannada",
    "guj": "Noto Sans Gujarati",
    "pan": "Noto Sans Gurmukhi",
    "ori": "Noto Sans Oriya",
    "urd": "Noto Nastaliq Urdu",
    "ara": "Noto Naskh Arabic",
}


def _pt_to_twips(pt: float) -> int:
    return max(0, int(round(float(pt) * 20.0)))


def _pt_to_emu(pt: float) -> int:
    return max(9525, int(round(float(pt) * 12700.0)))


def _xml_clean(text: str) -> str:
    """Strips XML 1.0 illegal control characters and escapes special XML entities."""
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", str(text or ""))
    return xml_escape(cleaned)


# ------------------------------------------------------------------
# 1. Zero-Dependency DOCX Writer (OOXML)
# ------------------------------------------------------------------

def write_structured_docx(
    structured_pages: Sequence[Dict[str, Any]],
    *,
    target_lang: str = "hin",
    book_title: str = "Document",
) -> bytes:
    """Writes a valid `.docx` OOXML archive honoring indents, spacing, alignment, RTL & images."""
    rtl = is_rtl(target_lang)
    norm_tgt = (target_lang or "").strip().lower()
    cs_font = _DOCX_FONT_BY_LANG.get(norm_tgt, "Noto Sans")
    latin_font = cs_font if norm_tgt in ("eng", "en") else "Calibri"

    media_files: List[Tuple[str, str, bytes]] = []  # (rId, filename, bytes)
    img_exts_used: set[str] = set()
    body_xml_parts: List[str] = []

    first_pg = structured_pages[0] if structured_pages else {}
    pw_tw = _pt_to_twips(float(first_pg.get("width_pt", 595.0)))
    ph_tw = _pt_to_twips(float(first_pg.get("height_pt", 842.0)))
    m_tw = _pt_to_twips(float(first_pg.get("margin_pt", 54.0)))
    show_hdr = bool(first_pg.get("show_header", False))
    hdr_txt = str(first_pg.get("header_text") or book_title).strip()
    show_ftr = bool(first_pg.get("show_footer", False)) or bool(first_pg.get("show_page_numbers", True))
    ftr_txt = str(first_pg.get("footer_text") or "").strip()

    for pg_idx, pg in enumerate(structured_pages):
        if pg_idx > 0:
            body_xml_parts.append('<w:p><w:r><w:br w:type="page"/></w:r></w:p>')

        blocks = pg.get("blocks") or []
        if not blocks and (pg.get("translated_text") or "").strip():
            blocks = [
                {
                    "type": "paragraph",
                    "text": p,
                    "alignment": "right" if rtl else "left",
                    "first_line_indent_pt": 0.0,
                    "space_after_pt": 6.0,
                    "font_size": float(pg.get("font_size", 11.5)),
                    "line_spacing": float(pg.get("line_spacing", 1.4)),
                }
                for p in split_paragraph_texts(str(pg.get("translated_text") or ""))
            ]

        for blk in blocks:
            btype = blk.get("type", "paragraph")
            if btype == "image" and blk.get("data"):
                ext = str(blk.get("ext", "png")).lower()
                if ext == "jpeg":
                    ext = "jpg"
                img_idx = len(media_files) + 1
                rid = f"rIdImg{img_idx}"
                fname = f"image{img_idx}.{ext}"
                media_files.append((rid, fname, bytes(blk["data"])))
                img_exts_used.add(ext)

                max_w_pt = max(100.0, float(pg.get("width_pt", 595.0)) - 2.0 * float(pg.get("margin_pt", 54.0)))
                w_pt = min(max_w_pt, float(blk.get("width_pt", 240.0)))
                h_pt = float(blk.get("height_pt", 160.0)) * (w_pt / max(1.0, float(blk.get("width_pt", 240.0))))
                cx, cy = _pt_to_emu(w_pt), _pt_to_emu(h_pt)
                body_xml_parts.append(
                    f'<w:p><w:pPr><w:jc w:val="center"/></w:pPr><w:r><w:drawing>'
                    f'<wp:inline xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing">'
                    f'<wp:extent cx="{cx}" cy="{cy}"/>'
                    f'<wp:docPr id="{img_idx}" name="Picture {img_idx}"/>'
                    f'<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
                    f'<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
                    f'<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
                    f'<pic:nvPicPr><pic:cNvPr id="{img_idx}" name="{fname}"/><pic:cNvPicPr/></pic:nvPicPr>'
                    f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
                    f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
                    f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>'
                    f"</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>"
                )
                continue

            txt = str(blk.get("text") or "").strip()
            if not txt:
                continue

            align = str(blk.get("alignment") or ("right" if rtl else "left"))
            jc_val = {"left": "left", "center": "center", "right": "right", "justify": "both"}.get(align, "left")
            fs_pt = float(blk.get("font_size", 11.5))
            sz_half_pt = max(14, int(round(fs_pt * 2.0)))
            ls_mult = float(blk.get("line_spacing", 1.4))
            line_240 = max(240, int(round(ls_mult * 240.0)))
            after_tw = _pt_to_twips(float(blk.get("space_after_pt", 6.0)))
            first_ind_tw = _pt_to_twips(float(blk.get("first_line_indent_pt", 0.0)))
            left_ind_tw = _pt_to_twips(18.0) if btype == "list_item" else 0
            hanging_ind_tw = _pt_to_twips(9.0) if btype == "list_item" else 0

            ppr_parts = [f'<w:jc w:val="{jc_val}"/>']
            if rtl:
                ppr_parts.append("<w:bidi/>")
            ppr_parts.append(f'<w:spacing w:after="{after_tw}" w:line="{line_240}" w:lineRule="auto"/>')
            if first_ind_tw > 0 or left_ind_tw > 0 or hanging_ind_tw > 0:
                ind_attrs = []
                if left_ind_tw > 0:
                    ind_attrs.append(f'w:left="{left_ind_tw}"')
                if hanging_ind_tw > 0:
                    ind_attrs.append(f'w:hanging="{hanging_ind_tw}"')
                elif first_ind_tw > 0:
                    ind_attrs.append(f'w:firstLine="{first_ind_tw}"')
                ppr_parts.append(f"<w:ind {' '.join(ind_attrs)}/>")

            def _build_run_xml(seg_text: str, *, prepend_br: bool = False) -> str:
                is_ascii_seg = bool(seg_text) and all(ord(ch) < 128 for ch in seg_text)
                run_cs_font = latin_font if is_ascii_seg else cs_font
                seg_rpr = [
                    f'<w:rFonts w:ascii="{xml_escape(latin_font)}" '
                    f'w:hAnsi="{xml_escape(latin_font)}" '
                    f'w:cs="{xml_escape(run_cs_font)}"/>',
                    f'<w:sz w:val="{sz_half_pt}"/><w:szCs w:val="{sz_half_pt}"/>',
                ]
                if btype == "heading":
                    seg_rpr.append("<w:b/><w:bCs/>")
                if rtl and not is_ascii_seg:
                    seg_rpr.append("<w:rtl/>")
                br_xml = "<w:br/>" if prepend_br else ""
                t_xml = f'<w:t xml:space="preserve">{_xml_clean(seg_text)}</w:t>' if seg_text else ""
                return f"<w:r><w:rPr>{''.join(seg_rpr)}</w:rPr>{br_xml}{t_xml}</w:r>"

            # Support soft inner line breaks via <w:br/> and script-split Latin vs Indic/RTL runs
            lines = txt.split("\n")
            para_runs_xml: List[str] = []
            for l_idx, ln_txt in enumerate(lines):
                segs = re.findall(r"[\x20-\x7E]+|[^\x20-\x7E]+", ln_txt) if ln_txt else [""]
                for s_idx, seg in enumerate(segs):
                    para_runs_xml.append(_build_run_xml(seg, prepend_br=(l_idx > 0 and s_idx == 0)))

            body_xml_parts.append(
                f"<w:p><w:pPr>{''.join(ppr_parts)}</w:pPr>{''.join(para_runs_xml)}</w:p>"
            )

    # Section properties (page size, margins, optional header/footer references)
    sect_refs = ""
    extra_rels: List[str] = []
    extra_overrides: List[str] = []
    if show_hdr and hdr_txt:
        sect_refs += '<w:headerReference w:type="default" r:id="rIdHdr1"/>'
        extra_rels.append(
            '<Relationship Id="rIdHdr1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/header" Target="header1.xml"/>'
        )
        extra_overrides.append(
            '<Override PartName="/word/header1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.header+xml"/>'
        )
    if show_ftr:
        sect_refs += '<w:footerReference w:type="default" r:id="rIdFtr1"/>'
        extra_rels.append(
            '<Relationship Id="rIdFtr1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer" Target="footer1.xml"/>'
        )
        extra_overrides.append(
            '<Override PartName="/word/footer1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/>'
        )

    sect_pr = (
        f"<w:sectPr>{sect_refs}"
        f'<w:pgSz w:w="{pw_tw}" w:h="{ph_tw}"/>'
        f'<w:pgMar w:top="{m_tw}" w:right="{m_tw}" w:bottom="{m_tw}" w:left="{m_tw}" w:header="450" w:footer="450"/>'
        f"</w:sectPr>"
    )

    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f"<w:body>{''.join(body_xml_parts)}{sect_pr}</w:body></w:document>"
    )

    img_rel_xml = "".join(
        f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/{fname}"/>'
        for rid, fname, _data in media_files
    )
    doc_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        f"{''.join(extra_rels)}{img_rel_xml}</Relationships>"
    )
    root_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
        "</Relationships>"
    )

    mime_by_ext = {"png": "image/png", "jpg": "image/jpeg", "gif": "image/gif", "bmp": "image/bmp"}
    img_defaults = "".join(
        f'<Default Extension="{ext}" ContentType="{mime_by_ext.get(ext, "image/png")}"/>'
        for ext in sorted(img_exts_used)
    )
    content_types_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        f"{img_defaults}"
        '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        f"{''.join(extra_overrides)}</Types>"
    )

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types_xml.encode("utf-8"))
        zf.writestr("_rels/.rels", root_rels_xml.encode("utf-8"))
        zf.writestr("word/_rels/document.xml.rels", doc_rels_xml.encode("utf-8"))
        zf.writestr("word/document.xml", document_xml.encode("utf-8"))
        if show_hdr and hdr_txt:
            hdr_xml = (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<w:hdr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                f'<w:p><w:pPr><w:jc w:val="right"/></w:pPr><w:r><w:rPr><w:sz w:val="18"/></w:rPr>'
                f'<w:t xml:space="preserve">{_xml_clean(hdr_txt)}</w:t></w:r></w:p></w:hdr>'
            )
            zf.writestr("word/header1.xml", hdr_xml.encode("utf-8"))
        if show_ftr:
            ftr_label = f"{ftr_txt} · " if ftr_txt else ""
            ftr_xml = (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<w:ftr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                f'<w:p><w:pPr><w:jc w:val="center"/></w:pPr><w:r><w:rPr><w:sz w:val="18"/></w:rPr>'
                f'<w:t xml:space="preserve">{_xml_clean(ftr_label)}Page </w:t></w:r>'
                '<w:r><w:fldChar w:fldCharType="begin"/></w:r>'
                '<w:r><w:instrText xml:space="preserve"> PAGE </w:instrText></w:r>'
                '<w:r><w:fldChar w:fldCharType="end"/></w:r></w:p></w:ftr>'
            )
            zf.writestr("word/footer1.xml", ftr_xml.encode("utf-8"))
        for _rid, fname, data in media_files:
            zf.writestr(f"word/media/{fname}", data)
    return buf.getvalue()


# ------------------------------------------------------------------
# 2. Zero-Dependency XLSX Writer (OOXML)
# ------------------------------------------------------------------

def write_structured_xlsx(
    structured_pages: Sequence[Dict[str, Any]],
    *,
    target_lang: str = "hin",
    book_title: str = "Book",
) -> bytes:
    """
    Writes a valid `.xlsx` workbook with a frozen-header `Book` sheet containing:
    `Page | Para # | Type | Original | Translated` (wrapped text, readable widths, full Unicode).
    """
    rows_data: List[Tuple[int, int, str, str, str]] = []
    for pg in structured_pages:
        pn = int(pg.get("page_number", 1))
        orig_paras = split_paragraph_texts(str(pg.get("original_text") or ""))
        text_blocks = [b for b in (pg.get("blocks") or []) if b.get("type") != "image" and str(b.get("text") or "").strip()]
        if not text_blocks and (pg.get("translated_text") or "").strip():
            text_blocks = [{"type": "paragraph", "text": p} for p in split_paragraph_texts(str(pg.get("translated_text") or ""))]
        for p_idx, blk in enumerate(text_blocks, start=1):
            orig_seg = orig_paras[p_idx - 1] if (p_idx - 1) < len(orig_paras) else (str(pg.get("original_text") or "") if p_idx == 1 else "")
            rows_data.append((pn, p_idx, str(blk.get("type", "paragraph")), orig_seg, str(blk.get("text") or "")))

    # Build deduplicated sharedStrings table
    ss_list: List[str] = []
    ss_map: Dict[str, int] = {}

    def _ss_idx(val: str) -> int:
        # Excel hard cell limit is 32,767 characters; cap safely at 32,700
        s = str(val or "")
        if len(s) > 32700:
            s = s[:32697] + "..."
        if s not in ss_map:
            ss_map[s] = len(ss_list)
            ss_list.append(s)
        return ss_map[s]

    headers = ["Page", "Para #", "Type", "Original", f"Translated ({target_lang})"]
    row_xmls: List[str] = []

    # Row 1: bold header (style s="1")
    hdr_cells = "".join(
        f'<c r="{col}1" t="s" s="1"><v>{_ss_idx(h)}</v></c>'
        for col, h in zip(("A", "B", "C", "D", "E"), headers)
    )
    row_xmls.append(f'<row r="1" ht="22" customHeight="1">{hdr_cells}</row>')

    # Data rows (style s="2" = wrapped text, top-aligned)
    for r_i, (pn, p_num, btype, orig_s, trans_s) in enumerate(rows_data, start=2):
        cells = (
            f'<c r="A{r_i}" s="2"><v>{pn}</v></c>'
            f'<c r="B{r_i}" s="2"><v>{p_num}</v></c>'
            f'<c r="C{r_i}" t="s" s="2"><v>{_ss_idx(btype)}</v></c>'
            f'<c r="D{r_i}" t="s" s="2"><v>{_ss_idx(orig_s)}</v></c>'
            f'<c r="E{r_i}" t="s" s="2"><v>{_ss_idx(trans_s)}</v></c>'
        )
        row_xmls.append(f'<row r="{r_i}">{cells}</row>')

    sheet_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<sheetViews><sheetView tabSelected="1" workbookViewId="0">'
        '<pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/>'
        "</sheetView></sheetViews>"
        "<cols>"
        '<col min="1" max="1" width="8" customWidth="1"/>'
        '<col min="2" max="2" width="9" customWidth="1"/>'
        '<col min="3" max="3" width="13" customWidth="1"/>'
        '<col min="4" max="4" width="52" customWidth="1"/>'
        '<col min="5" max="5" width="56" customWidth="1"/>'
        "</cols>"
        f"<sheetData>{''.join(row_xmls)}</sheetData></worksheet>"
    )

    ss_items = "".join(f'<si><t xml:space="preserve">{_xml_clean(s)}</t></si>' for s in ss_list)
    shared_strings_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" count="{len(ss_list)}" uniqueCount="{len(ss_list)}">'
        f"{ss_items}</sst>"
    )

    styles_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<fonts count="2">'
        '<font><sz val="11"/><name val="Noto Sans"/></font>'
        '<font><b/><sz val="11"/><color rgb="FFFFFFFF"/><name val="Noto Sans"/></font>'
        "</fonts>"
        '<fills count="3">'
        '<fill><patternFill patternType="none"/></fill>'
        '<fill><patternFill patternType="gray125"/></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FF1E3A5F"/></patternFill></fill>'
        "</fills>"
        '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>'
        '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
        '<cellXfs count="3">'
        '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
        '<xf numFmtId="0" fontId="1" fillId="2" borderId="0" xfId="0" applyFont="1" applyFill="1" applyAlignment="1">'
        '<alignment vertical="center" wrapText="1"/></xf>'
        '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0" applyAlignment="1">'
        '<alignment vertical="top" wrapText="1"/></xf>'
        "</cellXfs></styleSheet>"
    )

    workbook_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<sheets><sheet name="Book" sheetId="1" r:id="rId1"/></sheets></workbook>'
    )
    wb_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/sharedStrings" Target="sharedStrings.xml"/>'
        '<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
        "</Relationships>"
    )
    root_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
        "</Relationships>"
    )
    content_types_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        '<Override PartName="/xl/sharedStrings.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sharedStrings+xml"/>'
        '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
        "</Types>"
    )

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types_xml.encode("utf-8"))
        zf.writestr("_rels/.rels", root_rels_xml.encode("utf-8"))
        zf.writestr("xl/_rels/workbook.xml.rels", wb_rels_xml.encode("utf-8"))
        zf.writestr("xl/workbook.xml", workbook_xml.encode("utf-8"))
        zf.writestr("xl/styles.xml", styles_xml.encode("utf-8"))
        zf.writestr("xl/sharedStrings.xml", shared_strings_xml.encode("utf-8"))
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml.encode("utf-8"))
    return buf.getvalue()


# ------------------------------------------------------------------
# 3. Reflowed Structured PDF Writer (HarfBuzz Indic/RTL + Indents + Images)
# ------------------------------------------------------------------

def write_structured_pdf(
    structured_pages: Sequence[Dict[str, Any]],
    *,
    target_lang: str = "hin",
    book_title: str = "Document",
) -> bytes:
    """Renders structured pages to a HarfBuzz-shaped PDF preserving indents, justify, RTL & images."""
    rtl = is_rtl(target_lang)
    dir_attr = "rtl" if rtl else "ltr"
    font_path = resolve_script_font_path(target_lang)
    archive = None
    font_css_rule = ""
    font_family = "sans-serif"
    if font_path and Path(font_path).is_file():
        fp = Path(font_path)
        archive = pymupdf.Archive(str(fp.parent))
        font_css_rule = f"@font-face {{ font-family: 'LocalScript'; src: url('{fp.name}'); }} "
        font_family = "'LocalScript', sans-serif"

    doc = pymupdf.open()
    try:
        if not structured_pages:
            doc.new_page(width=595.0, height=842.0)
        for pg in structured_pages:
            pw = float(pg.get("width_pt", 595.0))
            ph = float(pg.get("height_pt", 842.0))
            m = float(pg.get("margin_pt", 54.0))
            page = doc.new_page(width=pw, height=ph)

            if pg.get("show_header") and pg.get("header_text"):
                page.insert_htmlbox(
                    pymupdf.Rect(m, 14, pw - m, m - 6),
                    f'<div dir="{dir_attr}">{html_lib.escape(str(pg["header_text"]))}</div>',
                    css=f"{font_css_rule}div{{font-family:{font_family};font-size:8.5pt;color:#64748b;text-align:right;}}",
                    archive=archive,
                )

            blocks = pg.get("blocks") or []
            html_parts: List[str] = []
            for blk in blocks:
                btype = blk.get("type", "paragraph")
                if btype == "image" and blk.get("data"):
                    ext = str(blk.get("ext", "png")).lower()
                    mime = "image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext}"
                    b64 = base64.b64encode(bytes(blk["data"])).decode("ascii")
                    max_w = max(80.0, pw - 2 * m)
                    w_pt = min(max_w, float(blk.get("width_pt", 240.0)))
                    html_parts.append(
                        f'<div style="text-align:center;margin:8pt 0;"><img src="data:{mime};base64,{b64}" style="width:{w_pt:.1f}pt;max-width:100%;"/></div>'
                    )
                    continue
                txt = str(blk.get("text") or "").strip()
                if not txt:
                    continue
                safe = html_lib.escape(txt).replace("\n", "<br/>")
                align = str(blk.get("alignment") or ("right" if rtl else "left"))
                fs = float(blk.get("font_size", 11.5))
                ls = float(blk.get("line_spacing", 1.4))
                after = float(blk.get("space_after_pt", 6.0))
                ind = float(blk.get("first_line_indent_pt", 0.0))
                if btype == "heading":
                    html_parts.append(
                        f'<h2 style="font-size:{fs:.1f}pt;font-weight:bold;text-align:{align};margin:4pt 0 {after:.1f}pt 0;line-height:{ls:.2f};">{safe}</h2>'
                    )
                elif btype == "list_item":
                    html_parts.append(
                        f'<p style="font-size:{fs:.1f}pt;text-align:{align};margin:0 0 {after:.1f}pt 16pt;line-height:{ls:.2f};">{safe}</p>'
                    )
                else:
                    html_parts.append(
                        f'<p style="font-size:{fs:.1f}pt;text-align:{align};text-indent:{ind:.1f}pt;margin:0 0 {after:.1f}pt 0;line-height:{ls:.2f};">{safe}</p>'
                    )

            body_rect = pymupdf.Rect(m, m, pw - m, ph - m)
            if html_parts:
                plain_body_lines = [
                    str(blk.get("text") or "").strip()
                    for blk in blocks
                    if blk.get("type", "paragraph") != "image" and str(blk.get("text") or "").strip()
                ]
                plain_body_joined = "\n".join(plain_body_lines)
                has_non_ascii = any(ord(ch) >= 128 for ch in plain_body_joined)
                prev_xobjs = {int(x[0]) for x in page.get_xobjects()} if has_non_ascii else set()
                page.insert_htmlbox(
                    body_rect,
                    with_visible_full_stops(f'<div dir="{dir_attr}">{"".join(html_parts)}</div>'),
                    css=f"{font_css_rule}div,p,h2{{font-family:{font_family};color:#111827;}}",
                    archive=archive,
                    scale_low=0.45,
                )
                if has_non_ascii and plain_body_joined:
                    try:
                        import re as _re_at
                        import unicodedata as _ud_at
                        from exporters.layout_math import _pdf_utf16be_hex

                        for xid in [int(x[0]) for x in page.get_xobjects() if int(x[0]) not in prev_xobjs]:
                            raw_x = doc.xref_stream(xid)
                            if raw_x:
                                silenced = _re_at.sub(
                                    rb"BT\b([\s\S]*?)ET\b",
                                    rb"/Span <</ActualText <> >> BDC BT\1ET EMC",
                                    raw_x,
                                )
                                doc.update_stream(xid, silenced)
                        clean_u = _ud_at.normalize("NFC", plain_body_joined)
                        page.insert_text(
                            pymupdf.Point(body_rect.x0 + 0.5, body_rect.y0 + 10.0),
                            " ",
                            fontsize=8.0,
                            fontname="helv",
                            render_mode=3,
                        )
                        contents = page.get_contents()
                        if contents:
                            last_xref = contents[-1]
                            raw_s = doc.xref_stream(last_xref)
                            wrapped = (
                                f"/Span <</ActualText <{_pdf_utf16be_hex(clean_u)}>>> BDC\n".encode("ascii")
                                + raw_s
                                + b"\nEMC\n"
                            )
                            doc.update_stream(last_xref, wrapped)
                    except Exception as _sup_exc:
                        from services.runtime_incident_store import record_runtime_incident as _rec_inc
                        _rec_inc("exporters.format_writers", "line_573", _sup_exc, severity="debug")

            if pg.get("show_footer") or pg.get("show_page_numbers", True):
                ftr_bits = []
                if pg.get("show_footer") and pg.get("footer_text"):
                    ftr_bits.append(str(pg["footer_text"]))
                if pg.get("show_page_numbers", True):
                    ftr_bits.append(f"Page {pg.get('page_number', 1)}")
                if ftr_bits:
                    page.insert_htmlbox(
                        pymupdf.Rect(m, ph - m + 8, pw - m, ph - 12),
                        f'<div>{html_lib.escape(" · ".join(ftr_bits))}</div>',
                        css=f"{font_css_rule}div{{font-family:{font_family};font-size:8.5pt;color:#64748b;text-align:center;}}",
                        archive=archive,
                    )

        return doc.tobytes(garbage=3, deflate=True, clean=True)
    finally:
        doc.close()


# ------------------------------------------------------------------
# 4. Structured HTML / TXT / MD Writers
# ------------------------------------------------------------------

def write_structured_html(
    structured_pages: Sequence[Dict[str, Any]],
    *,
    target_lang: str = "hin",
    book_title: str = "Document",
) -> bytes:
    rtl = is_rtl(target_lang)
    dir_attr = "rtl" if rtl else "ltr"
    sections: List[str] = []
    for pg in structured_pages:
        parts: List[str] = []
        for blk in pg.get("blocks") or []:
            btype = blk.get("type", "paragraph")
            if btype == "image" and blk.get("data"):
                ext = str(blk.get("ext", "png")).lower()
                mime = "image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext}"
                b64 = base64.b64encode(bytes(blk["data"])).decode("ascii")
                parts.append(f'<div style="text-align:center;margin:12px 0;"><img src="data:{mime};base64,{b64}" style="max-width:100%;"/></div>')
                continue
            txt = str(blk.get("text") or "").strip()
            if not txt:
                continue
            safe = html_lib.escape(txt).replace("\n", "<br/>")
            align = str(blk.get("alignment") or ("right" if rtl else "left"))
            ind = float(blk.get("first_line_indent_pt", 0.0))
            if btype == "heading":
                parts.append(f'<h2 style="text-align:{align};">{safe}</h2>')
            else:
                parts.append(f'<p style="text-align:{align};text-indent:{ind:.1f}pt;">{safe}</p>')
        sections.append(f'<section class="page" data-page="{pg.get("page_number", 1)}">{"".join(parts)}</section>')

    doc_html = (
        f'<!DOCTYPE html><html lang="{html_lib.escape(target_lang)}" dir="{dir_attr}">'
        f'<head><meta charset="UTF-8"/><title>{html_lib.escape(book_title)}</title>'
        "<style>body{font-family:'Noto Sans',system-ui,sans-serif;max-width:860px;margin:24px auto;padding:0 20px;line-height:1.65;color:#111827;}"
        ".page{margin-bottom:28px;padding-bottom:18px;border-bottom:1px solid #e5e7eb;}</style></head>"
        f"<body>{''.join(sections)}</body></html>"
    )
    return doc_html.encode("utf-8")


def write_structured_txt(structured_pages: Sequence[Dict[str, Any]]) -> bytes:
    out: List[str] = []
    for pg in structured_pages:
        pn = int(pg.get("page_number", 1))
        paras = [str(b.get("text") or "").strip() for b in (pg.get("blocks") or []) if b.get("type") != "image" and str(b.get("text") or "").strip()]
        body = "\n\n".join(paras) if paras else str(pg.get("translated_text") or "").strip()
        out.append(f"=== Page {pn} ===\n{body}")
    return "\n\n".join(out).encode("utf-8")


def write_structured_md(structured_pages: Sequence[Dict[str, Any]], *, book_title: str = "Document") -> bytes:
    out: List[str] = [f"# {book_title}"]
    for pg in structured_pages:
        pn = int(pg.get("page_number", 1))
        lines: List[str] = [f"## Page {pn}"]
        for blk in pg.get("blocks") or []:
            if blk.get("type") == "image":
                continue
            txt = str(blk.get("text") or "").strip()
            if not txt:
                continue
            if blk.get("type") == "heading":
                lines.append(f"### {txt}")
            else:
                lines.append(txt)
        out.append("\n\n".join(lines))
    return "\n\n".join(out).encode("utf-8")


# ------------------------------------------------------------------
# 5. Unified Dispatcher
# ------------------------------------------------------------------

def render_structured_document(
    pages: Sequence[Dict[str, Any]],
    *,
    output_format: str,
    target_lang: str = "hin",
    source_lang: str = "eng",
    doc_stem: str = "document",
    book_title: str = "",
    stage: str = "PROOFREAD",
    version: int = 1,
    source_pdf_path: Optional[str] = None,
    include_images: bool = True,
) -> Dict[str, Any]:
    """
    Renders `pages` into any of `pdf`, `docx`, `xlsx`, `html`, `txt`, `md` with zero
    external office-library dependencies and global-standard self-describing filenames.
    """
    from services.file_naming import build_standard_output_filename

    fmt = (output_format or "pdf").strip().lower()
    if fmt not in SUPPORTED_OUTPUT_FORMATS:
        raise ValueError(f"Unsupported output format '{fmt}'. Choose from {', '.join(SUPPORTED_OUTPUT_FORMATS)}.")

    title = book_title or doc_stem.replace("_", " ")
    structured = build_structured_pages(
        pages,
        target_lang=target_lang,
        source_pdf_path=source_pdf_path,
        include_images=include_images and fmt in ("pdf", "docx", "html"),
    )

    if fmt == "docx":
        data = write_structured_docx(structured, target_lang=target_lang, book_title=title)
        mime = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    elif fmt == "xlsx":
        data = write_structured_xlsx(structured, target_lang=target_lang, book_title=title)
        mime = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    elif fmt == "pdf":
        data = write_structured_pdf(structured, target_lang=target_lang, book_title=title)
        mime = "application/pdf"
    elif fmt == "html":
        data = write_structured_html(structured, target_lang=target_lang, book_title=title)
        mime = "text/html; charset=utf-8"
    elif fmt == "md":
        data = write_structured_md(structured, book_title=title)
        mime = "text/markdown; charset=utf-8"
    else:
        data = write_structured_txt(structured)
        mime = "text/plain; charset=utf-8"

    img_count = sum(1 for pg in structured for b in (pg.get("blocks") or []) if b.get("type") == "image")
    eff_stage = "BILINGUAL-QA" if fmt == "xlsx" and stage == "PROOFREAD" else stage
    std_fname = build_standard_output_filename(
        book_title or doc_stem,
        source_lang=source_lang,
        target_lang=target_lang,
        stage=eff_stage,
        ext=fmt,
        version=version,
    )
    return {
        "filename": std_fname,
        "bytes": data,
        "mime": mime,
        "format_ext": f".{fmt}",
        "page_count": len(structured),
        "preserved_images": img_count,
    }
