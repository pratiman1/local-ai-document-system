"""
extractors/block_preparer.py
----------------------------
Paragraph-aware, semantic block extraction and preparation module.
Reconstructs typed blocks from PyMuPDF dict data (blocks, lines, spans with font size, bold flags, coordinates):
- Block types: header, footer, page_number, heading, paragraph, bullet_item, side_box, side_box_label, caption, toc_line, mcq_question, mcq_option.
- Rules:
  1. Running headers and footers (e.g. 'Introduction to Front Office Department 15') are detected and kept separate with is_translatable=False.
  2. Bullet markers are stripped from text, but bullet structure is kept (type='bullet_item', bullet_char='•').
  3. Section numbers stay glued to heading (1.1, 1.2). Fix stray spaces like '1. 2'.
  4. Multi-line wrapped headings are consolidated into one heading block.
  5. Side boxes (e.g. Important, Tips, Note) are grouped with their label into one block and never inserted inside a paragraph.
  6. Dot leaders (.{4,}) are stripped before tokenizing; in TOC lines, right-aligned page numbers are kept as a separate field.
  7. Lines are joined only inside a single block, never across blocks.
"""

from collections import Counter
from dataclasses import dataclass, field, replace
from typing import List, Tuple, Dict, Any, Optional, Set
from pathlib import Path
import re
import pymupdf as fitz

from extractors.pdf_layout_analyzer import PDFLayoutAnalyzer
from extractors.hidden_text import visible_text
from extractors.index_pages import read_index_page, without_index_lines
from extractors.table_cells import TABLE_PLACE, TABLE_ROW, split_table_rows
from translation.page_joins import CONTINUATION, CONTINUES_ON_PAGE, JOINED_TYPE, OWN_TEXT


SIDEBOX_LABELS = {
    "important", "tips", "hint", "note", "do you know?", "did you know?", "caution", "warning"
}


# Raised when saved units can no longer be read as they are, so that they are built again.
UNIT_FORMAT = 6


@dataclass
class PreparedBlock:
    type: str               # 'header', 'footer', 'page_number', 'heading', 'paragraph', 'bullet_item', 'sub_item', 'side_box', 'side_box_label', 'caption', 'toc_line', 'mcq_question', 'mcq_option'
    text: str               # Cleaned text
    page: int               # 1-indexed page number
    bbox: List[float]       # [x0, y0, x1, y1]
    font_size: float        # Representative font size in pt
    is_bold: bool           # True if heading or bold span
    order: int              # Sequential ordering on page
    label: str = ""         # For side_box (e.g. 'Important', 'Tips') or sub_item
    section_number: str = ""# For headings (e.g. '1.1', '1.2', '1.3.2')
    bullet_char: str = ""   # For bullet_item (e.g. '•')
    toc_page: Optional[str] = None # For TOC line destination page
    list_group_id: Optional[str] = None # Group ID for ordered/unordered list items
    continuation_page: Optional[int] = None # Next page number if block continues across pages
    pages: List[int] = field(default_factory=list) # List of page numbers if block spans multiple pages
    is_translatable: bool = True
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "type": self.type,
            "text": self.text,
            "page": self.page,
            "bbox": [round(x, 1) for x in self.bbox],
            "font_size": round(self.font_size, 1),
            "is_bold": bool(self.is_bold),
            "order": self.order,
            "is_translatable": self.is_translatable,
        }
        if self.label:
            d["label"] = self.label
        if self.section_number:
            d["section_number"] = self.section_number
        if self.bullet_char:
            d["bullet_char"] = self.bullet_char
        if self.toc_page is not None:
            d["toc_page"] = self.toc_page
        if self.list_group_id:
            d["list_group_id"] = self.list_group_id
        if self.continuation_page is not None:
            d["continuation_page"] = self.continuation_page
        if self.pages:
            d["pages"] = self.pages
        if self.meta:
            d["meta"] = self.meta
        # Backwards compatibility fields for pipeline:
        d["block_id"] = self.order
        d["block_type"] = self.type
        d["page_number"] = self.page
        return d


def _join_line_spans(spans: List[Dict[str, Any]]) -> str:
    """Joins spans within a single PDF line, inserting a space across horizontal gaps."""
    if not spans:
        return ""
    parts: List[str] = []
    prev_x1: Optional[float] = None
    prev_txt = ""
    for s in spans:
        stxt = s.get("text", "")
        if not stxt:
            continue
        sbbox = s.get("bbox")
        if (
            parts
            and prev_txt
            and not prev_txt[-1].isspace()
            and not stxt[0].isspace()
            and not prev_txt.endswith("-")
            and sbbox
            and len(sbbox) >= 4
            and prev_x1 is not None
            and (float(sbbox[0]) - prev_x1) > 1.5
        ):
            parts.append(" ")
        parts.append(stxt)
        prev_txt = stxt
        if sbbox and len(sbbox) >= 4:
            prev_x1 = float(sbbox[2])
    return "".join(parts)


_LIST_LINE_START_RE = re.compile(
    r"^(?:([•●▪◦‣·*])(?:\s*(.*))?|([-–])(?:\s+(.*))?|(\d{1,2}[.)])(?:\s+(.*)|$))$"
)


def _match_list_line_start(line_text: str) -> Optional[Tuple[str, str]]:
    """Returns `(marker, remainder_text)` if `line_text` starts a bullet or numbered list item."""
    m = _LIST_LINE_START_RE.match((line_text or "").strip())
    if not m:
        return None
    if m.group(1) is not None:
        return m.group(1), (m.group(2) or "").strip()
    if m.group(3) is not None:
        return m.group(3), (m.group(4) or "").strip()
    if m.group(5) is not None:
        return m.group(5), (m.group(6) or "").strip()
    return None


def clean_block_text(text: str) -> str:
    """Cleans dot leaders, stray whitespace, soft hyphens, and spaces in section numbers."""
    if not text:
        return ""
    # 1. Strip dot leaders (4 or more consecutive dots)
    t = re.sub(r"\.{4,}", " ", text)
    # 2. Fix stray space in section numbers: '1. 1' -> '1.1', '1. 2' -> '1.2', '1. 3. 2' -> '1.3.2'
    t = re.sub(r"(^|\s)(\d+)\.\s+(\d+)\.\s+(\d+)(?=\s|\.|\t|$)", r"\1\2.\3.\4", t)
    t = re.sub(r"(^|\s)(\d+)\.\s+(\d+)(?=\s|\.|\t|$)", r"\1\2.\3", t)
    # 3. Strip soft hyphens and word-break hyphens followed by whitespace (e.g. RESPON- SIBILITIES)
    t = re.sub(r"(\w+)-\s*\n\s*(\w+)", r"\1\2", t)
    t = re.sub(r"\b([A-Za-z]+)-\s+([A-Za-z]+)\b", r"\1\2", t)
    # 4. Normalize tabs and newlines within the single block into spaces
    t = t.replace("\t", " ").replace("\n", " ").replace("\r", " ")
    t = re.sub(r"\s+", " ", t)
    return t.strip()


def is_border_or_dash_line(text: str) -> bool:
    """Checks if a text string consists only of dashes, underscores, dots, or decorative borders."""
    stripped = text.strip()
    if not stripped:
        return True
    if re.fullmatch(r"[\s\-_=—–―\.\*~|/\\#]{2,}", stripped):
        return True
    return False


def split_sentences_up_to_max(text: str, max_chars: int = 500) -> List[str]:
    """
    Splits text into sentence groups of at most max_chars (500).
    Splits at sentence ends (. ? ! followed by space or newline), never mid-sentence.
    Only if a single sentence is longer than 500 characters, splits at a semicolon or comma.
    """
    cleaned = clean_block_text(text)
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    raw_sentences = re.split(r"(?<=[.?!])\s+", cleaned)
    sentences: List[str] = []
    for s in raw_sentences:
        s = s.strip()
        if not s:
            continue
        if len(s) <= max_chars:
            sentences.append(s)
        else:
            # Single sentence longer than max_chars: split at semicolon or comma
            sub_parts = re.split(r"(?<=[;,])\s+", s)
            cur_sub = ""
            for sp in sub_parts:
                sp = sp.strip()
                if not sp:
                    continue
                if not cur_sub:
                    cur_sub = sp
                elif len(cur_sub) + 1 + len(sp) <= max_chars:
                    cur_sub += " " + sp
                else:
                    sentences.append(cur_sub)
                    cur_sub = sp
            if cur_sub:
                sentences.append(cur_sub)

    chunks: List[str] = []
    current_chunk = ""
    for s in sentences:
        if not current_chunk:
            current_chunk = s
        elif len(current_chunk) + 1 + len(s) <= max_chars:
            current_chunk += " " + s
        else:
            chunks.append(current_chunk)
            current_chunk = s
    if current_chunk:
        chunks.append(current_chunk)
    return chunks


@dataclass
class TranslationUnit:
    """
    Discrete translation unit representing a clean sentence group (<= 500 chars)
    or distinct layout element with precise bounding box and typography metadata.
    """
    unit_id: str               # Unique ID: e.g. 'p1_u1', 'p10_u14'
    page: int                  # 1-indexed page number
    block_type: str            # 'heading', 'paragraph', 'bullet_item', 'sub_item', 'side_box', 'caption', 'toc_line', 'header', 'page_number'
    bbox: List[float]          # Original bounding box [x0, y0, x1, y1]
    font_size: float           # Font size in pt
    is_bold: bool              # True if bold
    alignment: str             # 'left', 'center', 'right', 'justify'
    english_text: str          # Clean English text
    hindi_text: str = ""       # Translated Hindi text (Phase B)
    is_translatable: bool = True # False for header/page_number/border
    label: str = ""            # Label for side_box (e.g. 'Note', 'Important')
    section_number: str = ""   # Section number for headings (e.g. '1.1')
    bullet_char: str = ""      # Bullet character (e.g. '•')
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "unit_id": self.unit_id,
            "page": self.page,
            "block_type": self.block_type,
            "bbox": [round(x, 1) for x in self.bbox],
            "font_size": round(self.font_size, 1),
            "is_bold": bool(self.is_bold),
            "alignment": self.alignment,
            "english_text": self.english_text,
            "hindi_text": self.hindi_text,
            "is_translatable": self.is_translatable,
            "label": self.label,
            "section_number": self.section_number,
            "bullet_char": self.bullet_char,
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TranslationUnit":
        return cls(
            unit_id=d["unit_id"],
            page=d["page"],
            block_type=d["block_type"],
            bbox=d["bbox"],
            font_size=d["font_size"],
            is_bold=d.get("is_bold", False),
            alignment=d.get("alignment", "left"),
            english_text=d.get("english_text", ""),
            hindi_text=d.get("hindi_text", ""),
            is_translatable=d.get("is_translatable", True),
            label=d.get("label", ""),
            section_number=d.get("section_number", ""),
            bullet_char=d.get("bullet_char", ""),
            meta=d.get("meta", {}),
        )



class BlockPreparer:
    """Extracts semantic, paragraph-aware blocks from a fitz.Page."""

    def __init__(self, doc_or_path: Optional[Any] = None):
        self.analyzer = PDFLayoutAnalyzer(doc_or_path)

    def prepare_page(self, page: fitz.Page, page_number: int = 1) -> List[PreparedBlock]:
        """Processes a single page into an ordered list of PreparedBlocks."""
        p_rect = page.rect
        width = p_rect.width
        height = p_rect.height

        raw_dict = visible_text(page)
        text_blocks = [b for b in raw_dict.get("blocks", []) if b.get("type") == 0]
        index = read_index_page(raw_dict)
        if index:
            text_blocks = without_index_lines(text_blocks, index)
        raw_blocks = split_table_rows(text_blocks)

        prepared_blocks: List[PreparedBlock] = []
        order = 1

        # Check for TOC page by semantic keywords (never by hardcoded page number!)
        page_full_text = page.get_text().lower()
        is_toc = bool("table of contents" in page_full_text or re.search(r"^\s*contents\b", page_full_text, re.MULTILINE))
        # Check for MCQ page by semantic keywords (never by hardcoded page number!)
        is_mcq_context = bool("multiple choice questions" in page_full_text or "self-assessment questions" in page_full_text or "review questions" in page_full_text)

        # Separate header/footer blocks, side-boxes, and main body blocks
        sidebox_labels: List[Tuple[str, fitz.Rect, float, bool]] = []
        sidebox_bodies: List[Tuple[str, fitz.Rect, float, bool]] = []
        body_blocks: List[Dict[str, Any]] = []

        for b in raw_blocks:
            bbox = b.get("bbox", [0, 0, 0, 0])
            rect = fitz.Rect(bbox)
            lines = b.get("lines", [])
            if not lines:
                continue

            # Compute block font stats
            font_sizes = [s.get("size", 10.0) for l in lines for s in l.get("spans", [])]
            all_spans = [s for l in lines for s in l.get("spans", [])]
            avg_fs = sum(font_sizes) / len(font_sizes) if font_sizes else 10.0
            total_chars = sum(len(s.get("text", "").strip()) for s in all_spans)
            bold_chars = sum(
                len(s.get("text", "").strip())
                for s in all_spans
                if ("bold" in s.get("font", "").lower() or (s.get("flags", 0) & 16 != 0))
            )
            is_bold = (bold_chars / total_chars >= 0.50) if total_chars > 0 else False

            line_texts_raw = [_join_line_spans(l.get("spans", [])).strip() for l in lines]
            raw_text = "\n".join(lt for lt in line_texts_raw if lt).strip()
            if not raw_text:
                continue

            if TABLE_ROW in b:
                body_blocks.append({
                    "raw_block": b,
                    "bbox": bbox,
                    "rect": rect,
                    "lines": lines,
                    "avg_fs": avg_fs,
                    "is_bold": is_bold,
                    "raw_text": raw_text,
                    TABLE_ROW: b[TABLE_ROW],
                    TABLE_PLACE: b[TABLE_PLACE],
                })
                continue

            # -------------------------------------------------------------
            # RULE: Running Header and Page Number Identification
            # (Keep prominent bold / >=11.5pt top-of-page chapter/preface titles translatable!)
            # -------------------------------------------------------------
            is_top_prominent_title = (
                (avg_fs >= 11.5 or is_bold)
                and not re.match(r"^(?:\d+|[ivxlcdm]+)$", raw_text.strip(), re.IGNORECASE)
            )
            if rect.y1 < 65.0 and not is_top_prominent_title:
                # Top header band
                header_lines = []
                for l in lines:
                    line_txt = _join_line_spans(l.get("spans", [])).strip()
                    if line_txt:
                        header_lines.append((line_txt, l.get("bbox", bbox)))

                # Check if one line is page number and another is running header
                for h_txt, h_box in header_lines:
                    if re.match(r"^\d+$", h_txt):
                        prepared_blocks.append(PreparedBlock(
                            type="page_number",
                            text=h_txt,
                            page=page_number,
                            bbox=list(h_box),
                            font_size=avg_fs,
                            is_bold=is_bold,
                            order=order,
                            is_translatable=False,
                        ))
                        order += 1
                    else:
                        prepared_blocks.append(PreparedBlock(
                            type="header",
                            text=clean_block_text(h_txt),
                            page=page_number,
                            bbox=list(h_box),
                            font_size=avg_fs,
                            is_bold=is_bold,
                            order=order,
                            is_translatable=False,
                        ))
                        order += 1
                continue

            # Running footer band
            if rect.y0 > (height - 45.0) and avg_fs < 10.0:
                prepared_blocks.append(PreparedBlock(
                    type="footer",
                    text=clean_block_text(raw_text),
                    page=page_number,
                    bbox=list(bbox),
                    font_size=avg_fs,
                    is_bold=is_bold,
                    order=order,
                    is_translatable=False,
                ))
                order += 1
                continue

            # -------------------------------------------------------------
            # RULE: Side Box Detection
            # -------------------------------------------------------------
            txt_lower = raw_text.strip().lower()
            if txt_lower in SIDEBOX_LABELS and rect.width < 140.0 and rect.height < 45.0:
                sidebox_labels.append((raw_text.strip(), rect, avg_fs, is_bold))
                continue

            # Floating margin box (width < 140.0 located in outer margins)
            is_margin_box = False
            if rect.width < 140.0:
                # Left margin on even pages (x0 < 155) or Right margin on odd pages (x0 > 350)
                in_margin = (rect.x0 < 155.0 and rect.x1 < 165.0) or rect.x0 > 350.0
                # A short heading is just as narrow, but nothing is printed beside it.
                is_margin_box = in_margin and any(
                    other["bbox"][1] < rect.y1 - 2.0
                    and other["bbox"][3] > rect.y0 + 2.0
                    and (other["bbox"][0] >= rect.x1 or other["bbox"][2] <= rect.x0)
                    for other in raw_blocks
                    if other.get("lines")
                )

            if is_margin_box:
                sidebox_bodies.append((raw_text, rect, avg_fs, is_bold))
            else:
                body_blocks.append({
                    "raw_block": b,
                    "bbox": bbox,
                    "rect": rect,
                    "lines": lines,
                    "avg_fs": avg_fs,
                    "is_bold": is_bold,
                    "raw_text": raw_text,
                })

        # Pair side-box labels with their respective bodies
        paired_sideboxes: List[PreparedBlock] = []
        used_bodies = set()

        for lbl_text, lbl_rect, lbl_fs, lbl_bld in sidebox_labels:
            best_idx = None
            min_dist = float("inf")
            for idx, (b_text, b_rect, b_fs, b_bld) in enumerate(sidebox_bodies):
                if idx in used_bodies:
                    continue
                # Same horizontal side
                if abs(lbl_rect.x0 - b_rect.x0) < 60.0:
                    dist = abs(b_rect.y0 - lbl_rect.y1)
                    if dist < min_dist and dist < 150.0:
                        min_dist = dist
                        best_idx = idx

            if best_idx is not None:
                b_text, b_rect, b_fs, b_bld = sidebox_bodies[best_idx]
                used_bodies.add(best_idx)
                union_rect = list(lbl_rect | b_rect)
                cleaned_body = clean_block_text(b_text)
                paired_sideboxes.append(PreparedBlock(
                    type="side_box",
                    text=cleaned_body,
                    page=page_number,
                    bbox=union_rect,
                    font_size=b_fs,
                    is_bold=b_bld,
                    order=0,  # will assign later
                    label=lbl_text,
                    is_translatable=True,
                    meta={"label": lbl_text, "label_bbox": list(lbl_rect), "body_bbox": list(b_rect)},
                ))
            else:
                paired_sideboxes.append(PreparedBlock(
                    type="side_box_label",
                    text=lbl_text,
                    page=page_number,
                    bbox=list(lbl_rect),
                    font_size=lbl_fs,
                    is_bold=lbl_bld,
                    order=0,
                    label=lbl_text,
                    is_translatable=True,
                ))

        for idx, (b_text, b_rect, b_fs, b_bld) in enumerate(sidebox_bodies):
            if idx not in used_bodies:
                cleaned_body = clean_block_text(b_text)
                paired_sideboxes.append(PreparedBlock(
                    type="side_box",
                    text=cleaned_body,
                    page=page_number,
                    bbox=list(b_rect),
                    font_size=b_fs,
                    is_bold=b_bld,
                    order=0,
                    label="Note",
                    is_translatable=True,
                ))

        # -------------------------------------------------------------
        # Process Body Blocks (Headings, Paragraphs, Bullets, TOC, MCQs)
        # -------------------------------------------------------------
        def _reading_order(b: Dict[str, Any]) -> Tuple[float, ...]:
            if TABLE_ROW in b:
                top, left = b[TABLE_PLACE]
                return (round(top / 15.0), left, b[TABLE_ROW], b["rect"].x0)
            return (round(b["rect"].y0 / 15.0), b["rect"].x0, 0, 0)

        body_blocks.sort(key=_reading_order)

        # Merge standalone list-marker blocks (e.g. "1." in its own block) with adjacent same-row text block
        merged_body_blocks: List[Dict[str, Any]] = []
        b_idx = 0
        while b_idx < len(body_blocks):
            cur_b = body_blocks[b_idx]
            cur_rt = cur_b["raw_text"].strip()
            m_standalone = _match_list_line_start(cur_rt)
            if (
                m_standalone is not None
                and TABLE_ROW not in cur_b
                and m_standalone[1] == ""
                and (b_idx + 1) < len(body_blocks)
            ):
                nxt_b = body_blocks[b_idx + 1]
                if (
                    abs(float(nxt_b["rect"].y0) - float(cur_b["rect"].y0)) <= 6.0
                    and float(nxt_b["rect"].x0) > float(cur_b["rect"].x0)
                ):
                    u_rect = cur_b["rect"] | nxt_b["rect"]
                    comb_lines = list(cur_b["lines"]) + list(nxt_b["lines"])
                    merged_body_blocks.append({
                        "raw_block": cur_b["raw_block"],
                        "bbox": list(u_rect),
                        "rect": u_rect,
                        "lines": comb_lines,
                        "avg_fs": nxt_b["avg_fs"],
                        "is_bold": nxt_b["is_bold"],
                        "raw_text": f"{cur_rt} {nxt_b['raw_text']}".strip(),
                    })
                    b_idx += 2
                    continue
            merged_body_blocks.append(cur_b)
            b_idx += 1
        body_blocks = merged_body_blocks

        for bb in body_blocks:
            raw_text = bb["raw_text"]
            lines = bb["lines"]
            bbox = bb["bbox"]
            avg_fs = bb["avg_fs"]
            is_bold = bb["is_bold"]

            if TABLE_ROW in bb:
                prepared_blocks.append(PreparedBlock(
                    type="table_cell",
                    text=clean_block_text(raw_text),
                    page=page_number,
                    bbox=list(bbox),
                    font_size=avg_fs,
                    is_bold=is_bold,
                    order=order,
                    is_translatable=any(c.isalpha() for c in raw_text),
                    meta={TABLE_ROW: bb[TABLE_ROW]},
                ))
                order += 1
                continue

            # A. Table of Contents Line Processing
            if is_toc:
                for l in lines:
                    line_spans = l.get("spans", [])
                    line_txt = _join_line_spans(line_spans).strip()
                    if not line_txt:
                        continue
                    # Match right-aligned page number in TOC line
                    m_toc = re.search(r"^(.*?)(?:\s*\.{2,}|\s+)(\d+|[ivxldcm]+)\s*$", line_txt, re.IGNORECASE)
                    if m_toc:
                        toc_title = clean_block_text(m_toc.group(1))
                        toc_pg = m_toc.group(2).strip()
                    else:
                        toc_title = clean_block_text(line_txt)
                        toc_pg = None

                    prepared_blocks.append(PreparedBlock(
                        type="toc_line",
                        text=toc_title,
                        page=page_number,
                        bbox=list(l.get("bbox", bbox)),
                        font_size=avg_fs,
                        is_bold=is_bold,
                        order=order,
                        toc_page=toc_pg,
                        is_translatable=True,
                    ))
                    order += 1
                continue

            # A2. Mixed-block leading heading split (bold / larger heading line merged above body lines)
            if not is_mcq_context and len(lines) >= 2:
                l0_spans = lines[0].get("spans", [])
                l0_txt = _join_line_spans(l0_spans).strip()
                rest_spans = [s for l in lines[1:] for s in l.get("spans", [])]
                if l0_txt and rest_spans:
                    l0_sizes = [float(s.get("size", avg_fs)) for s in l0_spans]
                    rest_sizes = [float(s.get("size", avg_fs)) for s in rest_spans]
                    l0_fs = sum(l0_sizes) / len(l0_sizes) if l0_sizes else avg_fs
                    rest_fs = sum(rest_sizes) / len(rest_sizes) if rest_sizes else avg_fs
                    l0_chars = sum(len(s.get("text", "").strip()) for s in l0_spans) or 1
                    l0_bchars = sum(
                        len(s.get("text", "").strip())
                        for s in l0_spans
                        if ("bold" in s.get("font", "").lower() or (s.get("flags", 0) & 16 != 0))
                    )
                    rest_chars = sum(len(s.get("text", "").strip()) for s in rest_spans) or 1
                    rest_bchars = sum(
                        len(s.get("text", "").strip())
                        for s in rest_spans
                        if ("bold" in s.get("font", "").lower() or (s.get("flags", 0) & 16 != 0))
                    )
                    l0_bold = (l0_bchars / l0_chars) >= 0.50
                    rest_bold = (rest_bchars / rest_chars) >= 0.50
                    if (
                        len(l0_txt.split()) <= 12
                        and _match_list_line_start(l0_txt) is None
                        and not re.search(r"[.,;]$", l0_txt)
                        and ((l0_bold and not rest_bold) or (l0_fs >= rest_fs + 1.2))
                    ):
                        prepared_blocks.append(PreparedBlock(
                            type="heading",
                            text=clean_block_text(l0_txt),
                            page=page_number,
                            bbox=list(lines[0].get("bbox", bbox)),
                            font_size=l0_fs,
                            is_bold=l0_bold,
                            order=order,
                            is_translatable=True,
                        ))
                        order += 1
                        lines = lines[1:]
                        raw_text = "\n".join(
                            lt for lt in (_join_line_spans(l.get("spans", [])).strip() for l in lines) if lt
                        ).strip()
                        if not raw_text:
                            continue
                        bbox = [
                            min(l["bbox"][0] for l in lines),
                            min(l["bbox"][1] for l in lines),
                            max(l["bbox"][2] for l in lines),
                            max(l["bbox"][3] for l in lines),
                        ]
                        avg_fs = rest_fs
                        is_bold = rest_bold

            # B. Section Headings (including multi-line wrapped headings)
            # Checks for pattern '1.1 WHAT IS...', '1.2 ORGANIZATIONAL STRUCTURE OF FRONT\nOFFICE'
            sec_match = re.match(r"^(\d+\.\d+(?:\.\d+)*)\s*(.*)", raw_text, re.DOTALL)
            is_distinct_heading = (avg_fs >= 11.5 or is_bold) and (len(raw_text.splitlines()) <= 3)

            if sec_match:
                sec_num = sec_match.group(1).strip()
                sec_rest = clean_block_text(sec_match.group(2))
                full_heading = f"{sec_num} {sec_rest}".strip()
                prepared_blocks.append(PreparedBlock(
                    type="heading",
                    text=full_heading,
                    page=page_number,
                    bbox=list(bbox),
                    font_size=avg_fs,
                    is_bold=is_bold,
                    order=order,
                    section_number=sec_num,
                    is_translatable=True,
                ))
                order += 1
                continue

            if (
                is_distinct_heading
                and _match_list_line_start(raw_text.splitlines()[0]) is None
                and len(raw_text.split()) <= 12
            ):
                # Chapter / Section title without number
                cleaned_h = clean_block_text(raw_text)
                prepared_blocks.append(PreparedBlock(
                    type="heading",
                    text=cleaned_h,
                    page=page_number,
                    bbox=list(bbox),
                    font_size=avg_fs,
                    is_bold=is_bold,
                    order=order,
                    is_translatable=True,
                ))
                order += 1
                continue

            # C. Multiple Choice Questions (MCQ) & Options
            if is_mcq_context:
                # Question: e.g. "1. Which department..."
                q_match = re.match(r"^(\d+)\.\s*(.*)", raw_text, re.DOTALL)
                if q_match and not re.search(r"^[a-e]\.", raw_text):
                    q_num = q_match.group(1).strip()
                    q_text = clean_block_text(q_match.group(2))
                    prepared_blocks.append(PreparedBlock(
                        type="mcq_question",
                        text=f"{q_num}. {q_text}",
                        page=page_number,
                        bbox=list(bbox),
                        font_size=avg_fs,
                        is_bold=is_bold,
                        order=order,
                        section_number=q_num,
                        is_translatable=True,
                    ))
                    order += 1
                    continue

                # Option: e.g. "a. Housekeeping" or "b. Front Office"
                opt_match = re.match(r"^([a-e])\.\s*(.*)", raw_text, re.DOTALL)
                if opt_match:
                    opt_letter = opt_match.group(1).strip()
                    opt_text = clean_block_text(opt_match.group(2))
                    prepared_blocks.append(PreparedBlock(
                        type="mcq_option",
                        text=f"{opt_letter}. {opt_text}",
                        page=page_number,
                        bbox=list(bbox),
                        font_size=avg_fs,
                        is_bold=is_bold,
                        order=order,
                        label=opt_letter,
                        is_translatable=True,
                    ))
                    order += 1
                    continue

            # D. Bullet & Numbered List Items
            # A block may contain intro text followed by bullets/numbered items, or only list items
            has_bullet_symbol = ("•" in raw_text) or any(
                _match_list_line_start(_join_line_spans(l.get("spans", [])).strip()) is not None
                for l in lines
            )
            if has_bullet_symbol:
                bullet_groups = []
                cur_group = None
                for l in lines:
                    ltxt = _join_line_spans(l.get("spans", [])).strip()
                    if not ltxt:
                        continue
                    m_list = _match_list_line_start(ltxt)
                    first_span_txt = l["spans"][0].get("text", "").strip() if l.get("spans") else ""
                    if m_list is None and first_span_txt in ("•", "●", "▪", "-", "*", "–"):
                        m_list = (first_span_txt, ltxt[len(first_span_txt):].strip())
                    if m_list is not None:
                        if cur_group:
                            bullet_groups.append(cur_group)
                        marker_char, clean_line_txt = m_list
                        cur_group = {
                            "type": "bullet_item",
                            "bullet_char": marker_char or "•",
                            "lines": [l],
                            "texts": [clean_line_txt] if clean_line_txt else [],
                        }
                    else:
                        if cur_group is not None:
                            cur_group["lines"].append(l)
                            cur_group["texts"].append(ltxt)
                        else:
                            cur_group = {
                                "type": "paragraph",
                                "bullet_char": "",
                                "lines": [l],
                                "texts": [ltxt],
                            }
                if cur_group:
                    bullet_groups.append(cur_group)

                for bg in bullet_groups:
                    bg_lines = bg["lines"]
                    bg_x0 = min(l["bbox"][0] for l in bg_lines)
                    bg_y0 = min(l["bbox"][1] for l in bg_lines)
                    bg_x1 = max(l["bbox"][2] for l in bg_lines)
                    bg_y1 = max(l["bbox"][3] for l in bg_lines)
                    bg_text = clean_block_text(" ".join(bg["texts"]))
                    bg_bchar = bg.get("bullet_char") or "•"
                    if not bg_text:
                        continue

                    # Check for sub-items inside bullet item (e.g. "This is how it works:")
                    if "this is how it works:" in bg_text.lower():
                        idx_sub = bg_text.lower().find("this is how it works:")
                        main_b = clean_block_text(bg_text[:idx_sub])
                        sub_b = clean_block_text(bg_text[idx_sub:])
                        if main_b:
                            prepared_blocks.append(PreparedBlock(
                                type="bullet_item",
                                text=main_b,
                                page=page_number,
                                bbox=[round(bg_x0, 1), round(bg_y0, 1), round(bg_x1, 1), round((bg_y0 + bg_y1) / 2, 1)],
                                font_size=avg_fs,
                                is_bold=False,
                                order=order,
                                bullet_char=bg_bchar,
                                is_translatable=True,
                            ))
                            order += 1
                        if sub_b:
                            prepared_blocks.append(PreparedBlock(
                                type="sub_item",
                                text=sub_b,
                                page=page_number,
                                bbox=[round(bg_x0, 1), round((bg_y0 + bg_y1) / 2, 1), round(bg_x1, 1), round(bg_y1, 1)],
                                font_size=avg_fs,
                                is_bold=False,
                                order=order,
                                label="Attention card",
                                is_translatable=True,
                            ))
                            order += 1
                    elif bg["type"] == "bullet_item":
                        prepared_blocks.append(PreparedBlock(
                            type="bullet_item",
                            text=bg_text,
                            page=page_number,
                            bbox=[round(bg_x0, 1), round(bg_y0, 1), round(bg_x1, 1), round(bg_y1, 1)],
                            font_size=avg_fs,
                            is_bold=False,
                            order=order,
                            bullet_char=bg_bchar,
                            is_translatable=True,
                        ))
                        order += 1
                    else:
                        prepared_blocks.append(PreparedBlock(
                            type="paragraph",
                            text=bg_text,
                            page=page_number,
                            bbox=[round(bg_x0, 1), round(bg_y0, 1), round(bg_x1, 1), round(bg_y1, 1)],
                            font_size=avg_fs,
                            is_bold=is_bold,
                            order=order,
                            is_translatable=True,
                        ))
                        order += 1
                continue

            # E. Normal Body Paragraph
            cleaned_p = clean_block_text(raw_text)
            if cleaned_p:
                if len(cleaned_p) <= 500:
                    prepared_blocks.append(PreparedBlock(
                        type="paragraph",
                        text=cleaned_p,
                        page=page_number,
                        bbox=list(bbox),
                        font_size=avg_fs,
                        is_bold=is_bold,
                        order=order,
                        is_translatable=True,
                    ))
                    order += 1
                else:
                    # Split into sentence groups <= 500 chars
                    chunks = split_sentences_up_to_max(cleaned_p, 500)
                    total_chars = sum(len(c) for c in chunks) or 1
                    b_x0, b_y0, b_x1, b_y1 = bbox
                    total_h = b_y1 - b_y0
                    curr_y = b_y0
                    for c_idx, chunk in enumerate(chunks):
                        c_h = total_h * (len(chunk) / total_chars)
                        c_bbox = [b_x0, round(curr_y, 1), b_x1, round(curr_y + c_h, 1)]
                        curr_y += c_h
                        prepared_blocks.append(PreparedBlock(
                            type="paragraph",
                            text=chunk,
                            page=page_number,
                            bbox=c_bbox,
                            font_size=avg_fs,
                            is_bold=is_bold,
                            order=order,
                            is_translatable=True,
                            meta={"split_from_paragraph": True, "chunk_index": c_idx, "total_chunks": len(chunks)},
                        ))
                        order += 1

        # Each entry of an index is translated by itself, so that the export can sort the entries.
        for entry in index.entries if index else []:
            prepared_blocks.append(PreparedBlock(
                type="index_entry",
                text=clean_block_text(entry.text),
                page=page_number,
                bbox=list(entry.bbox),
                font_size=index.font_size,
                is_bold=False,
                order=order,
                is_translatable=not entry.is_letter,
            ))
            order += 1

        # Append paired side-boxes (kept cleanly isolated from paragraphs)
        for sb in paired_sideboxes:
            sb.order = order
            prepared_blocks.append(sb)
            order += 1

        # Assign list_group_id to runs of bullet_item and sub_item blocks
        list_idx = 1
        in_list = False
        current_list_id = f"list_p{page_number}_{list_idx}"
        for pb in prepared_blocks:
            if pb.type in ("bullet_item", "sub_item"):
                if not in_list:
                    in_list = True
                    current_list_id = f"list_p{page_number}_{list_idx}"
                pb.list_group_id = current_list_id
            else:
                if in_list and pb.is_translatable:
                    # Heading, paragraph, or translatable block breaks the list
                    in_list = False
                    list_idx += 1

        return prepared_blocks


def prepare_document_blocks(doc: fitz.Document) -> Dict[int, List[Dict[str, Any]]]:
    """
    Extracts prepared blocks across all pages of a PDF document with:
    1. Cross-page continuation healing (e.g. Page 15 block 20 continuing on Page 16).
    2. Proper list grouping (list_group_id).
    """
    preparer = BlockPreparer(doc)
    doc_blocks: Dict[int, List[PreparedBlock]] = {}
    for pno in range(len(doc)):
        page_num = pno + 1
        page = doc[pno]
        blocks = preparer.prepare_page(page, page_number=page_num)
        doc_blocks[page_num] = blocks

    # Cross-page continuation joining
    for p_num in range(1, len(doc)):
        curr_page_blocks = doc_blocks.get(p_num, [])
        next_page_blocks = doc_blocks.get(p_num + 1, [])
        if not curr_page_blocks or not next_page_blocks:
            continue

        # Find last translatable body block on current page (ignore headers/footers/side_box)
        last_body_blk = None
        for b in reversed(curr_page_blocks):
            if b.is_translatable and b.type not in ("header", "footer", "page_number", "side_box", "side_box_label"):
                last_body_blk = b
                break

        if not last_body_blk:
            continue

        last_text = last_body_blk.text.strip()
        ends_mid_sentence = bool(re.search(r"(?:[a-zA-Z0-9,\s\-]|and|or|of|the|to|in)$", last_text)) and not bool(re.search(r"[.?!:;]$", last_text))

        if ends_mid_sentence:
            # Find first translatable body block on next page
            first_next_body_blk = None
            for nb in next_page_blocks:
                if nb.is_translatable and nb.type not in ("header", "footer", "page_number", "side_box", "side_box_label"):
                    first_next_body_blk = nb
                    break

            if first_next_body_blk:
                next_text = first_next_body_blk.text.strip()
                if first_next_body_blk.type not in ("heading",) and (next_text and (next_text[0].islower() or not re.match(r"^\d+\.", next_text))):
                    # Join seamlessly across pages!
                    last_body_blk.text = clean_block_text(f"{last_text} {next_text}")
                    last_body_blk.continuation_page = p_num + 1
                    last_body_blk.pages = [p_num, p_num + 1]
                    last_body_blk.meta["continuation_absorbed"] = {
                        "from_page": p_num + 1,
                        "absorbed_type": first_next_body_blk.type,
                        "absorbed_bbox": first_next_body_blk.bbox,
                    }
                    # Mark next page block as absorbed so it is not repeated
                    first_next_body_blk.is_translatable = False
                    first_next_body_blk.meta["absorbed_into_page"] = p_num

    # Build final dictionary
    out_dict: Dict[int, List[Dict[str, Any]]] = {}
    for p_num, blks in doc_blocks.items():
        out_dict[p_num] = [b.to_dict() for b in blks if not b.meta.get("absorbed_into_page")]
    return out_dict


def build_translation_units_for_page(
    prepared_blocks: List[PreparedBlock],
    page_number: int,
    page_width: float = 612.0,
) -> List[TranslationUnit]:
    """
    Converts prepared blocks of a single page into discrete TranslationUnit records with:
    - Unique unit_id (p{page}_u{idx})
    - Exact layout coordinates and typography
    - Non-translatable headers, footers, and page numbers marked is_translatable=False
    - Dash/border lines filtered or marked is_translatable=False
    """
    units: List[TranslationUnit] = []
    unit_idx = 1

    for pb in prepared_blocks:
        # Check border/dash lines
        if is_border_or_dash_line(pb.text):
            pb.is_translatable = False

        # Determine alignment
        alignment = "left"
        if pb.type == "heading":
            mid_x = (pb.bbox[0] + pb.bbox[2]) / 2.0
            if abs(mid_x - page_width / 2.0) < 30.0 and (pb.bbox[2] - pb.bbox[0]) < (page_width * 0.75):
                alignment = "center"
            else:
                alignment = "left"
        elif pb.type in ("paragraph", "side_box"):
            alignment = "justify"
        elif pb.type in ("header", "page_number"):
            mid_x = (pb.bbox[0] + pb.bbox[2]) / 2.0
            alignment = "right" if mid_x > (page_width / 2.0) else "left"

        uid = f"p{page_number}_u{unit_idx}"
        unit_idx += 1

        units.append(TranslationUnit(
            unit_id=uid,
            page=page_number,
            block_type=pb.type,
            bbox=list(pb.bbox),
            font_size=pb.font_size,
            is_bold=pb.is_bold,
            alignment=alignment,
            english_text=pb.text,
            hindi_text="",
            is_translatable=pb.is_translatable,
            label=pb.label,
            section_number=pb.section_number,
            bullet_char=pb.bullet_char,
            meta=pb.meta,
        ))

    return units


_LEADING_NUMBER = re.compile(r"^(\d{1,4})\s+(?=\S*[^\W\d_])")
_TRAILING_NUMBER = re.compile(r"(?<=\S)\s+(\d{1,4})$")


def _split_page_number(text: str, page: int, offsets: Set[int]) -> Tuple[str, str, bool]:
    """A header line without the page number printed beside it, the number, and if the number came first."""
    for pattern, leads in ((_LEADING_NUMBER, True), (_TRAILING_NUMBER, False)):
        match = pattern.search(text)
        if match and int(match.group(1)) - page in offsets:
            return pattern.sub("", text).strip(), match.group(1), leads
    return text, "", False


def _mark_running_headers(doc_blocks: Dict[int, List[PreparedBlock]]) -> None:
    """
    Marks running headers and footers wherever they stand on the page, so that they are neither joined to a
    paragraph nor left inside the page text. A line is one when it repeats on three pages at one height, or
    when it stands at that height in the same type size (the header of a short chapter may appear once).
    """
    not_header = ("page_number", "side_box", "side_box_label")
    edges: List[Tuple[str, int, PreparedBlock]] = []
    for page, blocks in doc_blocks.items():
        worded = [b for b in blocks if b.type not in not_header and any(c.isalpha() for c in b.text)]
        if len(worded) < 2:
            continue
        top, bottom = min(b.bbox[1] for b in worded), max(b.bbox[3] for b in worded)
        for b in (b for b in worded if b.type not in ("table_cell", "index_entry")):
            one_line = b.bbox[3] - b.bbox[1] <= 2.0 * b.font_size and len(b.text) <= 90
            if not one_line or b.text.rstrip()[-1:] in ".!?;,":
                continue
            if b.bbox[1] <= top + 4.0:
                edges.append(("top", page, b))
            elif b.bbox[3] >= bottom - 4.0:
                edges.append(("bottom", page, b))

    # Printed page numbers run along with the pages, unlike the number in "Chapter 3".
    distances: Counter[int] = Counter()
    for _, page, b in edges:
        numbers = [m.group(1) for m in (_LEADING_NUMBER.search(b.text), _TRAILING_NUMBER.search(b.text)) if m]
        distances.update({int(n) - page for n in numbers})
    offsets = {distance for distance, count in distances.items() if count >= 3}

    lines = [(edge, page, b, *_split_page_number(b.text, page, offsets)) for edge, page, b in edges]
    seen: Dict[Tuple[str, str], List[Tuple[int, PreparedBlock]]] = {}
    for edge, page, b, text, _, _ in lines:
        seen.setdefault((edge, text.casefold()), []).append((page, b))
    places = [
        (edge, b.bbox[1], b.font_size)
        for (edge, _), found in seen.items()
        for _, b in found
        if len({page for page, other in found if abs(other.bbox[1] - b.bbox[1]) <= 4.0}) >= 3
    ]
    places = list({(edge, round(y), round(size, 1)) for edge, y, size in places})

    for edge, page, b, text, number, number_leads in lines:
        if not any(
            edge == place and abs(b.bbox[1] - y) <= 4.5 and abs(b.font_size - size) <= 0.6 for place, y, size in places
        ):
            continue
        b.type = "header"
        b.is_translatable = True
        b.label = b.section_number = b.bullet_char = ""
        if not number:
            continue
        x0, y0, x1, y1 = b.bbox
        cut = (x1 - x0) * len(number) / max(1, len(b.text))
        number_box = [x0, y0, x0 + cut, y1] if number_leads else [x1 - cut, y0, x1, y1]
        b.text = text
        b.bbox = [x0 + cut, y0, x1, y1] if number_leads else [x0, y0, x1 - cut, y1]
        blocks = doc_blocks[page]
        blocks.insert(
            blocks.index(b) + (0 if number_leads else 1),
            replace(b, type="page_number", text=number, bbox=number_box, is_translatable=False, meta={}),
        )


def _join_page_continuations(doc_blocks: Dict[int, List[PreparedBlock]], total_pages: int) -> None:
    """
    Joins a paragraph that runs over a page break to its first page, so that it is translated as one text.
    `translation.page_joins` later gives the second page its part back, at the place of the emptied block.
    """
    not_body = ("header", "footer", "page_number", "side_box", "side_box_label")
    own_units = ("table_cell", "index_entry")
    for p_num in range(1, total_pages):
        last = next(
            (b for b in reversed(doc_blocks.get(p_num, [])) if b.is_translatable and b.type not in not_body), None
        )
        following = next(
            (b for b in doc_blocks.get(p_num + 1, []) if b.is_translatable and b.type not in not_body), None
        )
        if last is None or following is None or following.type in ("heading", *own_units) or last.type in own_units:
            continue
        last_text, next_text = last.text.strip(), following.text.strip()
        ends_mid_sentence = bool(re.search(r"[a-zA-Z0-9,\s\-]$", last_text))
        if not ends_mid_sentence or not next_text or re.match(r"^\d+\.", next_text):
            continue
        last.text = clean_block_text(f"{last_text} {next_text}")
        last.continuation_page = p_num + 1
        last.pages = [p_num, p_num + 1]
        last.meta.update({CONTINUES_ON_PAGE: p_num + 1, OWN_TEXT: last_text})
        following.meta[JOINED_TYPE] = following.type
        following.type = CONTINUATION
        following.is_translatable = False


def build_document_translation_units(doc: fitz.Document) -> Dict[str, Any]:
    """
    Builds clean TranslationUnits for all pages of a document and returns a structured dictionary:
    {
        "total_pages": int,
        "pages": {
            "1": [unit_dict, ...],
            "2": [...],
        }
    }
    """
    preparer = BlockPreparer(doc)
    doc_blocks: Dict[int, List[PreparedBlock]] = {}
    for pno in range(len(doc)):
        p_num = pno + 1
        page = doc[pno]
        doc_blocks[p_num] = preparer.prepare_page(page, page_number=p_num)

    _mark_running_headers(doc_blocks)
    _join_page_continuations(doc_blocks, len(doc))

    pages_dict: Dict[str, List[Dict[str, Any]]] = {}
    for pno in range(len(doc)):
        p_num = pno + 1
        p_blocks = doc_blocks.get(p_num, [])
        p_width = doc[pno].rect.width
        units = build_translation_units_for_page(p_blocks, page_number=p_num, page_width=p_width)
        pages_dict[str(p_num)] = [u.to_dict() for u in units]

    return {
        "total_pages": len(doc),
        "unit_format": UNIT_FORMAT,
        "pages": pages_dict,
    }


def _prepare_page_slice_worker(args: Tuple[str, int, int]) -> Tuple[Dict[int, List[PreparedBlock]], Dict[int, float]]:
    """Top-level multiprocessing worker: prepares `PreparedBlock` objects for pages `[start_idx, end_idx)`."""
    pdf_path, start_idx, end_idx = args
    doc = fitz.open(pdf_path)
    try:
        preparer = BlockPreparer(doc)
        out_blocks: Dict[int, List[PreparedBlock]] = {}
        out_widths: Dict[int, float] = {}
        for pno in range(start_idx, min(end_idx, len(doc))):
            p_num = pno + 1
            page = doc[pno]
            out_blocks[p_num] = preparer.prepare_page(page, page_number=p_num)
            out_widths[p_num] = float(page.rect.width)
        return out_blocks, out_widths
    finally:
        doc.close()


def build_document_translation_units_from_path(
    pdf_path: str,
    *,
    max_workers: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Phase 5 Multi-Core Process-Pool Unit Builder:
    Extracts `PreparedBlock` objects across multiple CPU processes when `total_pages >= 24`
    (utilizing 20 vCPUs on GPU servers), then applies the exact same cross-page continuation
    joining as `build_document_translation_units(doc)`. Falls back seamlessly to single-process.
    """
    import os as _os
    from concurrent.futures import ProcessPoolExecutor

    doc = fitz.open(pdf_path)
    total_pages = len(doc)
    if total_pages < 24:
        try:
            return build_document_translation_units(doc)
        finally:
            doc.close()
    doc.close()

    cores = max(1, int(_os.cpu_count() or 2))
    workers = max_workers if max_workers is not None else min(12, max(1, cores - 2))
    if workers <= 1:
        doc = fitz.open(pdf_path)
        try:
            return build_document_translation_units(doc)
        finally:
            doc.close()

    chunk_sz = max(10, (total_pages + workers - 1) // workers)
    tasks = [(str(pdf_path), st, min(total_pages, st + chunk_sz)) for st in range(0, total_pages, chunk_sz)]
    doc_blocks: Dict[int, List[PreparedBlock]] = {}
    page_widths: Dict[int, float] = {}
    try:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            for part_blocks, part_widths in pool.map(_prepare_page_slice_worker, tasks):
                doc_blocks.update(part_blocks)
                page_widths.update(part_widths)
    except Exception:
        doc = fitz.open(pdf_path)
        try:
            return build_document_translation_units(doc)
        finally:
            doc.close()

    _mark_running_headers(doc_blocks)
    _join_page_continuations(doc_blocks, total_pages)

    pages_dict: Dict[str, List[Dict[str, Any]]] = {}
    for pno in range(total_pages):
        p_num = pno + 1
        p_blocks = doc_blocks.get(p_num, [])
        p_width = page_widths.get(p_num, 595.0)
        units = build_translation_units_for_page(p_blocks, page_number=p_num, page_width=p_width)
        pages_dict[str(p_num)] = [u.to_dict() for u in units]

    return {
        "total_pages": total_pages,
        "unit_format": UNIT_FORMAT,
        "pages": pages_dict,
    }

