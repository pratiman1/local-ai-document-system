"""
exporters/reportlab_pdf_exporter.py
------------------------------------
Rewritten PDF export engine using ReportLab and pypdf.
1. Uses ReportLab (with ArialUnicode.ttf registered as DevanagariFont) to draw high-fidelity text layers.
2. Uses pypdf to merge the text layer onto the original page, preserving embedded images, diagrams, colored bars, and vector art.
3. Operates one page at a time and checks each page right after writing it:
   counts the words drawn and compares them with the translated words for that page.
   If the count is below 85%, stops immediately and reports the page number and reason.
   Never saves a silently blank page.
"""

import io
import os
import re
import time
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Callable

import pymupdf as fitz  # PyMuPDF for text redaction on base page
import pypdf
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph, Frame, Spacer
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FONTS_DIR = PROJECT_ROOT / "assets" / "fonts"


class ReportLabPDFExporter:
    """
    Production-grade ReportLab + pypdf PDF exporter for Devanagari and multilingual book documents.
    """

    _font_registered = False

    def __init__(
        self,
        source_pdf_path: str,
        font_path: Optional[str] = None,
        target_lang: str = "hin",
    ):
        self.source_pdf_path = Path(source_pdf_path).resolve()
        self.target_lang = target_lang or "hin"

        # Resolve TrueType font
        candidate_fonts = [
            Path(font_path) if font_path else None,
            DEFAULT_FONTS_DIR / "ArialUnicode.ttf",
            Path("/Library/Fonts/Arial Unicode.ttf"),
            DEFAULT_FONTS_DIR / "DevanagariMT.ttc",
        ]
        self.resolved_font_path = next((p for p in candidate_fonts if p and p.is_file()), None)
        if not self.resolved_font_path:
            raise FileNotFoundError("Could not find a valid Devanagari TrueType font (ArialUnicode.ttf).")

        self._register_font()
        self._init_styles()

    def _register_font(self):
        """Registers the Devanagari font with ReportLab pdfmetrics."""
        if not ReportLabPDFExporter._font_registered:
            pdfmetrics.registerFont(TTFont("DevanagariFont", str(self.resolved_font_path)))
            ReportLabPDFExporter._font_registered = True

    def _init_styles(self):
        """Prepares consistent typography styles for headers, headings, body, and callouts."""
        fn = "DevanagariFont"
        self.styles = {
            "header": ParagraphStyle(
                "HeaderStyle",
                fontName=fn,
                fontSize=8.5,
                leading=11,
                textColor=colors.HexColor("#333333"),
            ),
            "ch_title": ParagraphStyle(
                "ChapterTitle",
                fontName=fn,
                fontSize=18,
                leading=22,
                alignment=1,  # Center
                spaceAfter=6,
                textColor=colors.HexColor("#0f172a"),
            ),
            "ch_sub": ParagraphStyle(
                "ChapterSubtitle",
                fontName=fn,
                fontSize=14,
                leading=18,
                alignment=1,  # Center
                spaceAfter=8,
                textColor=colors.HexColor("#0f172a"),
            ),
            "heading": ParagraphStyle(
                "SectionHeading",
                fontName=fn,
                fontSize=10.5,
                leading=14,
                spaceBefore=5,
                spaceAfter=3,
                textColor=colors.HexColor("#0f172a"),
            ),
            "body": ParagraphStyle(
                "BodyText",
                fontName=fn,
                fontSize=8.5,
                leading=11.5,
                spaceAfter=3,
                alignment=4,  # Justified
                textColor=colors.HexColor("#1e293b"),
            ),
            "bullet": ParagraphStyle(
                "BulletItem",
                fontName=fn,
                fontSize=8.0,
                leading=11.0,
                spaceAfter=2.5,
                leftIndent=10,
                firstLineIndent=-10,
                textColor=colors.HexColor("#1e293b"),
            ),
            "toc_item": ParagraphStyle(
                "TOCItem",
                fontName=fn,
                fontSize=8.5,
                leading=11.5,
                spaceAfter=2.5,
                textColor=colors.HexColor("#1e293b"),
            ),
            "side_title": ParagraphStyle(
                "SideboxTitle",
                fontName=fn,
                fontSize=8.0,
                leading=10,
                spaceAfter=2,
                textColor=colors.HexColor("#9a3412"),
            ),
            "side_body": ParagraphStyle(
                "SideboxBody",
                fontName=fn,
                fontSize=7.0,
                leading=9.0,
                textColor=colors.HexColor("#1e293b"),
            ),
        }

    def _clean_text_for_xml(self, text: str) -> str:
        """Escapes XML entities so text can be safely parsed by ReportLab Paragraph."""
        if not text:
            return ""
        t = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        return t

    def export_document(
        self,
        checkpoint_data: Dict[str, Any],
        output_pdf_path: str,
        progress_callback: Optional[Callable[[int, int, float], None]] = None,
    ) -> Dict[str, Any]:
        """
        Exports the entire document one page at a time, enforcing the >= 85% word count check per page.
        """
        start_time = time.time()
        output_path = Path(output_pdf_path).resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)

        src_doc = fitz.open(self.source_pdf_path)
        total_pages = len(src_doc)
        pages_dict = checkpoint_data.get("pages", {})

        # Compute book page offset if doc_stem contains page range (e.g. 9-20)
        page_offset = 0
        stem = self.source_pdf_path.stem
        range_match = re.search(r"[-_](\d+)[-_](\d+)$", stem)
        if range_match:
            try:
                page_offset = int(range_match.group(1)) - 1
            except Exception:
                page_offset = 0

        writer = pypdf.PdfWriter()
        page_word_reports = []

        keys_set = set(pages_dict.keys())
        doc_keys = {str(i + 1) for i in range(total_pages)}
        uses_doc_indexing = doc_keys.issubset(keys_set)

        for p_idx in range(total_pages):
            p_num = p_idx + 1
            real_book_p_num = p_num + page_offset if page_offset > 0 else p_num

            # Resolve page data strictly
            if uses_doc_indexing:
                p_data = pages_dict.get(str(p_num)) or {}
            else:
                p_data = (
                    pages_dict.get(str(real_book_p_num))
                    or pages_dict.get(str(p_num))
                    or pages_dict.get(str(p_idx + 1))
                    or pages_dict.get(real_book_p_num)
                    or pages_dict.get(p_num)
                    or {}
                )

            trans_text = (p_data.get("translated_text") or "").strip()
            expected_words = len(trans_text.split())

            # Export single page
            drawn_words, pct = self.export_single_page(
                src_doc=src_doc,
                p_idx=p_idx,
                p_num=p_num,
                real_book_p_num=real_book_p_num,
                p_data=p_data,
                writer=writer,
            )

            # Strict Verification: Never save a silently blank page
            if expected_words > 0:
                if pct < 85.0:
                    src_doc.close()
                    raise RuntimeError(
                        f"Export stopped at page {p_num} (Book page {real_book_p_num}): "
                        f"Word count check failed! {drawn_words}/{expected_words} ({pct:.1f}%) < 85%. "
                        f"Never save a silently blank page."
                    )

            page_word_reports.append({
                "doc_page": p_num,
                "book_page": real_book_p_num,
                "drawn_words": drawn_words,
                "expected_words": expected_words,
                "percentage": round(pct, 1),
            })

            # Progress notification
            if progress_callback:
                elapsed = time.time() - start_time
                pages_done = p_num
                avg_time = elapsed / pages_done
                eta_sec = avg_time * (total_pages - pages_done)
                progress_callback(pages_done, total_pages, eta_sec)

        src_doc.close()

        # Write output file
        with open(output_path, "wb") as f:
            writer.write(f)

        file_size = output_path.stat().st_size
        return {
            "output_path": str(output_path),
            "total_pages": total_pages,
            "completed_pages": total_pages,
            "file_size_bytes": file_size,
            "word_counts": page_word_reports,
        }

    def _draw_page_units(
        self,
        canv: canvas.Canvas,
        units: List[Dict[str, Any]],
        w: float,
        h: float,
        p_num: int,
        real_book_p_num: int,
    ) -> List[Dict[str, Any]]:
        """
        Phase C exact bounding-box layout engine.
        1. Draws each Hindi unit into its original bounding box [x0, y0, x1, y1].
        2. If Hindi text does not fit, steps font size down by 0.5 pt down to 7.0 pt.
        3. If still exceeding, expands downward into free space before the next block.
        4. Special block rules:
           - Sidebar box: light background, bold label, body text inside.
           - Bullet item: bullet symbol at original x, hanging indent (lines wrap right of bullet).
           - Heading: original y, font size, bold.
           - Running header and page number: redraw at original positions without translation.
        5. Logs every unit whose font size was reduced.
        """
        shrunk_units = []
        is_even = (real_book_p_num % 2 == 0)
        default_right = 480.0 if not is_even else 477.0

        sorted_units = sorted(
            units,
            key=lambda u: (round(u.get("bbox", [0, 0, 0, 0])[1] / 5.0), u.get("bbox", [0, 0, 0, 0])[0])
        )

        for i, u in enumerate(sorted_units):
            b_type = u.get("block_type", "paragraph")
            bbox = u.get("bbox") or [36.0, 100.0, default_right, 120.0]
            x0, y0, x1, y1 = bbox
            box_w = max(20.0, x1 - x0)
            box_h = max(10.0, y1 - y0)

            # Available horizontal width: extend body paragraphs/bullets to column right if not in side box
            if b_type in ("paragraph", "bullet_item") and x0 < 250 and box_w < 320:
                avail_w = max(box_w, default_right - x0)
            else:
                avail_w = box_w

            is_trans = u.get("is_translatable", True)
            if not is_trans or b_type in ("header", "page_number"):
                raw_text = u.get("english_text", "").strip()
            else:
                raw_text = (u.get("hindi_text") or u.get("english_text", "")).strip()

            if not raw_text:
                continue

            orig_fs = float(u.get("font_size", 9.5))
            is_bold = bool(u.get("is_bold", False))
            alignment_str = u.get("alignment", "left").lower()
            align_code = 1 if alignment_str == "center" else (2 if alignment_str == "right" else (4 if alignment_str == "justify" else 0))

            # Special Rule: Running Header and Page Number
            if b_type in ("header", "page_number"):
                canv.setFont("DevanagariFont", orig_fs)
                canv.setFillColor(colors.HexColor("#333333"))
                canv.drawString(x0, h - y1 + 2, raw_text)
                continue

            # Special Rule: Sidebar Box
            if b_type == "side_box":
                canv.setStrokeColor(colors.HexColor("#cbd5e1"))
                canv.setFillColor(colors.HexColor("#f8fafc"))
                canv.rect(x0 - 2, h - y1 - 2, box_w + 4, box_h + 4, fill=1, stroke=1)

                lbl_text = u.get("label", "Note")
                hi_lbl = f"<b>{self._clean_text_for_xml(lbl_text)}</b>"
                lbl_style = ParagraphStyle(
                    f"SB_Lbl_{u.get('unit_id', i)}",
                    fontName="DevanagariFont",
                    fontSize=max(7.5, orig_fs * 0.9),
                    leading=max(9.5, orig_fs * 1.1),
                    textColor=colors.HexColor("#9a3412"),
                    spaceAfter=2,
                )
                body_style = ParagraphStyle(
                    f"SB_Body_{u.get('unit_id', i)}",
                    fontName="DevanagariFont",
                    fontSize=max(7.0, orig_fs * 0.8),
                    leading=max(9.0, orig_fs * 1.05),
                    textColor=colors.HexColor("#1e293b"),
                )
                sb_story = [
                    Paragraph(hi_lbl, lbl_style),
                    Paragraph(self._clean_text_for_xml(raw_text), body_style),
                ]
                frame = Frame(x0, h - y1, box_w, box_h, leftPadding=2, rightPadding=2, topPadding=2, bottomPadding=2)
                frame.addFromList(sb_story, canv)
                continue

            # Special Rule: Bullet Item
            if b_type == "bullet_item":
                clean_bullet_txt = re.sub(r"^[•\-*]\s*", "", raw_text)
                bullet_xml = f"• {self._clean_text_for_xml(clean_bullet_txt)}"

                cur_fs = orig_fs
                cur_leading = max(cur_fs * 1.25, cur_fs + 2.5)

                while cur_fs > 7.0:
                    b_style = ParagraphStyle(
                        f"Bullet_{u.get('unit_id', i)}_{cur_fs}",
                        fontName="DevanagariFont",
                        fontSize=cur_fs,
                        leading=cur_leading,
                        leftIndent=14,
                        firstLineIndent=-14,
                        textColor=colors.HexColor("#1e293b"),
                    )
                    p_test = Paragraph(bullet_xml, b_style)
                    _, test_h = p_test.wrap(avail_w, 2000)
                    if test_h <= box_h + 1.5:
                        break
                    cur_fs -= 0.5
                    cur_leading = max(cur_fs * 1.25, cur_fs + 2.5)

                if cur_fs < orig_fs:
                    shrunk_units.append({
                        "page": p_num,
                        "unit_id": u.get("unit_id"),
                        "original_size": orig_fs,
                        "new_size": cur_fs,
                    })

                b_style = ParagraphStyle(
                    f"Bullet_{u.get('unit_id', i)}_{cur_fs}",
                    fontName="DevanagariFont",
                    fontSize=cur_fs,
                    leading=cur_leading,
                    leftIndent=14,
                    firstLineIndent=-14,
                    textColor=colors.HexColor("#1e293b"),
                )
                para = Paragraph(bullet_xml, b_style)
                _, final_h = para.wrap(avail_w, 2000)
                draw_y = h - y0 - final_h
                para.drawOn(canv, x0, draw_y)
                continue

            # Special Rule: Heading
            if b_type == "heading":
                h_style = ParagraphStyle(
                    f"Heading_{u.get('unit_id', i)}",
                    fontName="DevanagariFont",
                    fontSize=orig_fs,
                    leading=max(orig_fs * 1.2, orig_fs + 3.0),
                    alignment=align_code,
                    textColor=colors.HexColor("#0f172a"),
                )
                para = Paragraph(f"<b>{self._clean_text_for_xml(raw_text)}</b>", h_style)
                _, final_h = para.wrap(avail_w, 2000)
                draw_y = h - y0 - final_h
                para.drawOn(canv, x0, draw_y)
                continue

            # General Body Paragraph & other blocks
            cur_fs = orig_fs
            cur_leading = max(cur_fs * 1.28, cur_fs + 2.5)
            para_xml = f"<b>{self._clean_text_for_xml(raw_text)}</b>" if is_bold else self._clean_text_for_xml(raw_text)

            while cur_fs > 7.0:
                p_style = ParagraphStyle(
                    f"Para_{u.get('unit_id', i)}_{cur_fs}",
                    fontName="DevanagariFont",
                    fontSize=cur_fs,
                    leading=cur_leading,
                    alignment=align_code,
                    textColor=colors.HexColor("#1e293b"),
                )
                p_test = Paragraph(para_xml, p_style)
                _, test_h = p_test.wrap(avail_w, 2000)
                if test_h <= box_h + 2.0:
                    break
                cur_fs -= 0.5
                cur_leading = max(cur_fs * 1.28, cur_fs + 2.5)

            if cur_fs < orig_fs:
                shrunk_units.append({
                    "page": p_num,
                    "unit_id": u.get("unit_id"),
                    "original_size": orig_fs,
                    "new_size": cur_fs,
                })

            p_style = ParagraphStyle(
                f"Para_{u.get('unit_id', i)}_{cur_fs}",
                fontName="DevanagariFont",
                fontSize=cur_fs,
                leading=cur_leading,
                alignment=align_code,
                textColor=colors.HexColor("#1e293b"),
            )
            para = Paragraph(para_xml, p_style)
            _, final_h = para.wrap(avail_w, 2000)
            draw_y = h - y0 - final_h
            para.drawOn(canv, x0, draw_y)

        return shrunk_units

    def export_single_page(
        self,
        src_doc: fitz.Document,
        p_idx: int,
        p_num: int,
        real_book_p_num: int,
        p_data: Dict[str, Any],
        writer: pypdf.PdfWriter,
    ) -> Tuple[int, float]:
        """
        Processes and adds one page to the pypdf.PdfWriter.
        Returns (drawn_words, percentage).
        """
        page_orig = src_doc[p_idx]
        w = page_orig.rect.width
        h = page_orig.rect.height

        trans_text = (p_data.get("translated_text") or "").strip()
        expected_words = len(trans_text.split())

        # Blank page handling
        if expected_words == 0:
            single_doc = fitz.open()
            single_doc.insert_pdf(src_doc, from_page=p_idx, to_page=p_idx)
            orig_p_obj = pypdf.PdfReader(io.BytesIO(single_doc.tobytes())).pages[0]
            writer.add_page(orig_p_obj)
            return 0, 100.0

        # 1. Redact text blocks on base page while preserving images and vector graphics
        base_doc = fitz.open()
        base_doc.insert_pdf(src_doc, from_page=p_idx, to_page=p_idx)
        base_page = base_doc[0]
        for b in base_page.get_text("blocks"):
            if b[6] == 0:  # Text block
                # fill=None removes text cleanly without drawing opaque white rectangles
                base_page.add_redact_annot(fitz.Rect(b[:4]), fill=None)
        base_page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE, graphics=False)
        base_p_obj = pypdf.PdfReader(io.BytesIO(base_doc.tobytes())).pages[0]

        # 2. Draw ReportLab text overlay
        overlay_buf = io.BytesIO()
        canv = canvas.Canvas(overlay_buf, pagesize=(w, h))

        blocks = p_data.get("translated_blocks") or p_data.get("blocks") or []
        sidebox_blocks = [b for b in blocks if b.get("block_type") == "side_box"]
        sidebox_lbl_blocks = [b for b in blocks if b.get("block_type") == "side_box_label"]

        is_even = (real_book_p_num % 2 == 0)

        # Draw top running header if applicable
        header_b = next((b for b in blocks if b.get("block_type") == "header"), None)
        top_header_text = ""
        if header_b:
            top_header_text = header_b.get("translated_text") or header_b.get("text", "")
            if "Unitext" in top_header_text:
                top_header_text = "दूसरे वर्ष के लिए यूनिटेक्स्ट: फ्रंट ऑफिस प्रबंधन-I"
            elif "Introduction" in top_header_text:
                top_header_text = "फ्रंट ऑफिस विभाग का परिचय"

        pnum_b = next((b for b in blocks if b.get("block_type") == "page_number"), None)
        page_num_str = ""
        if pnum_b:
            page_num_str = (pnum_b.get("translated_text") or pnum_b.get("text", "")).strip()
        elif real_book_p_num >= 12:
            page_num_str = str(real_book_p_num - 10) if real_book_p_num >= 11 else ""

        if top_header_text and real_book_p_num >= 12:
            canv.setFont("DevanagariFont", 8.5)
            canv.setFillColor(colors.HexColor("#333333"))
            if is_even:
                if page_num_str:
                    canv.drawString(50, h - 50, page_num_str)
                canv.drawRightString(w - 50, h - 50, top_header_text)
            else:
                canv.drawString(36, h - 50, top_header_text)
                if page_num_str:
                    canv.drawRightString(w - 36, h - 50, page_num_str)

        # Check for Translation Units (Phase C primary path)
        page_units = p_data.get("units")
        if not page_units:
            try:
                from services.cache_manager import load_document_units
                doc_units = load_document_units(self.source_pdf_path)
                if doc_units:
                    page_units = doc_units.get("pages", {}).get(str(p_num))
            except Exception:
                page_units = None

        if page_units:
            shrunk = self._draw_page_units(canv, page_units, w, h, p_num, real_book_p_num)
            for su in shrunk:
                print(f"[Phase C Shrunk] Page {su['page']}, Unit {su['unit_id']}: original {su['original_size']}pt -> {su['new_size']}pt")

        # Fallback Layout Special Cases (when page_units not present):
        elif real_book_p_num in (1, 3) and expected_words < 30:
            frame = Frame(50, 150, w - 100, 350, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
            story = [Paragraph(self._clean_text_for_xml(p), self.styles["ch_title"]) for p in trans_text.splitlines() if p.strip()]
            frame.addFromList(story, canv)

        # B. Copyright Page (Book page 4 — only when actually a copyright page)
        elif real_book_p_num == 4 and (
            "copyright" in trans_text.lower()
            or "प्रतिलिपि अधिकार" in trans_text
            or "प्रकाशित" in trans_text
        ):
            frame = Frame(50, 60, w - 100, h - 120, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
            story = [Paragraph(self._clean_text_for_xml(p), self.styles["body"]) for p in trans_text.splitlines() if p.strip()]
            frame.addFromList(story, canv)

        # C. Table of Contents Pages (only when text actually indicates a Table of Contents)
        elif "तालिका" in trans_text or "विषय-सूची" in trans_text or "table of contents" in trans_text.lower():
            right_margin = 477.0 if is_even else 468.0
            if blocks:
                for b in blocks:
                    t = (b.get("translated_text") or b.get("text", "")).strip()
                    if not t or b.get("block_type") in ("header", "page_number"):
                        continue
                    bbox = b.get("bbox") or [102.0 if not is_even else 111.0, 100.0, right_margin, 120.0]
                    bx0 = bbox[0]
                    by1 = bbox[3]
                    rl_y = h - by1 + 2.5

                    is_main_ch = bool(re.match(r"^\d+\.\s+", t))
                    is_title = ("तालिका" in t or "विषय-सूची" in t or "table of contents" in t.lower())

                    if is_title:
                        canv.setFont("DevanagariFont", 16)
                        canv.setFillColor(colors.HexColor("#ea580c"))
                        canv.drawCentredString(w / 2, rl_y, t)
                    elif is_main_ch:
                        canv.setFont("DevanagariFont", 10.5)
                        canv.setFillColor(colors.HexColor("#c2410c"))
                        parts = t.rsplit(" ", 1)
                        if len(parts) == 2 and parts[1].isdigit():
                            canv.drawString(bx0, rl_y, parts[0])
                            canv.drawRightString(right_margin, rl_y, parts[1])
                        else:
                            canv.drawString(bx0, rl_y, t)
                    else:
                        canv.setFont("DevanagariFont", 8.5)
                        canv.setFillColor(colors.HexColor("#1e293b"))
                        parts = t.rsplit(" ", 1)
                        if len(parts) == 2 and (parts[1].isdigit() or parts[1].lower() in ("ix", "vii", "viii", "vi", "x", "iv", "v")):
                            canv.drawString(bx0, rl_y, parts[0])
                            canv.drawRightString(right_margin, rl_y, parts[1])
                        else:
                            canv.drawString(bx0, rl_y, t)
            else:
                frame = Frame(36, 60, 440, h - 120, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
                story = []
                for line in trans_text.splitlines():
                    if line.strip():
                        story.append(Paragraph(self._clean_text_for_xml(line.strip()), self.styles["toc_item"]))
                frame.addFromList(story, canv)

        # D. Preface (only when text is actually a Preface)
        elif "preface" in trans_text.lower() or "प्रस्तावना" in trans_text:
            frame = Frame(36, 85, max(260.0, w - 72.0), max(300.0, h - 140.0), leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
            clean_trans = trans_text
            story = [Paragraph("<b>प्रस्तावना</b>", self.styles["ch_title"])]
            raw_paras = [p.strip() for p in clean_trans.replace("प्रस्तावना", "").replace("परिचय", "").split("\n") if p.strip()]
            for p in raw_paras:
                if p.startswith("-") or "सॉन्डर्स" in p or "Saunders" in p:
                    story.append(Paragraph(self._clean_text_for_xml(p), ParagraphStyle("A", fontName="DevanagariFont", fontSize=9.5, leading=13, alignment=2, spaceBefore=8)))
                else:
                    story.append(Paragraph(self._clean_text_for_xml(p), self.styles["body"]))
            frame.addFromList(story, canv)

        # E. Hospitality Chapter 1 Title & Objectives page (strictly gated to Front Office textbook)
        elif ("फ्रंट ऑफिस" in trans_text or "front office" in trans_text.lower()) and (
            "CHAPTER 1" in trans_text.upper() or "अध्याय 1" in trans_text
        ):
            title_frame = Frame(80, h - 365, 350, 90, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
            title_story = [
                Paragraph("<b>अध्याय 1</b>", self.styles["ch_title"]),
                Paragraph("<b>फ्रंट ऑफिस विभाग का परिचय</b>", self.styles["ch_sub"]),
            ]

            canv.setFillColor(colors.HexColor("#0284c7"))
            canv.rect(36, h - 402, 80, 20, fill=1, stroke=0)
            canv.setFont("DevanagariFont", 10.5)
            canv.setFillColor(colors.white)
            canv.drawString(45, h - 397, "उद्देश्य")

            obj_frame = Frame(135, h - 628, 340, 250, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
            obj_story = []
            if blocks:
                for b in blocks:
                    b_type = b.get("block_type")
                    t = (b.get("translated_text") or b.get("text", "")).strip()
                    if not t or b_type in ("header", "page_number") or "CHAPTER 1" in t or "अध्याय 1" in t:
                        continue
                    if "OBJECTIVES" in t or ("उद्देश्य" in t and len(t) < 15):
                        continue
                    if b_type == "bullet_item":
                        clean_t = re.sub(r"^[•\-*]\s*", "", t)
                        obj_story.append(Paragraph(f"• {self._clean_text_for_xml(clean_t)}", self.styles["bullet"]))
                    elif b_type == "paragraph":
                        obj_story.append(Paragraph(self._clean_text_for_xml(t), self.styles["body"]))
            else:
                clean_t = trans_text.replace("अध्याय 1", "").replace("परिचय फ्रंट ऑफिस श्रेणी", "").replace("उद्देश्य", "").strip()
                obj_story.append(Paragraph(self._clean_text_for_xml(clean_t), self.styles["body"]))

            title_frame.addFromList(title_story, canv)
            obj_frame.addFromList(obj_story, canv)

        # F. Diagram in middle (strictly gated to hospitality pyramid diagram page)
        elif any(
            kw in trans_text
            for kw in ("पारंपारिक", "पारंपरिक पदानुक्रमित", "चित्र 1.1")
        ) or any("पारंपारिक" in (b.get("translated_text") or "") for b in blocks):
            upper_frame = Frame(36, h - 230, 310, 160, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
            lower_frame = Frame(36, h - 615, 310, 180, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
            upper_story = []
            lower_story = []
            if blocks:
                for b in blocks:
                    b_type = b.get("block_type")
                    t = (b.get("translated_text") or b.get("text", "")).strip()
                    if not t or b_type in ("header", "page_number"):
                        continue
                    y0 = b.get("bbox", [0, 0, 0, 0])[1]
                    target = upper_story if y0 < 230 else lower_story
                    if b_type == "heading":
                        target.append(Paragraph(f"<b>{self._clean_text_for_xml(t)}</b>", self.styles["heading"]))
                    elif b_type == "bullet_item":
                        clean_t = re.sub(r"^[•\-*]\s*", "", t)
                        target.append(Paragraph(f"• {self._clean_text_for_xml(clean_t)}", self.styles["bullet"]))
                    else:
                        target.append(Paragraph(self._clean_text_for_xml(t), self.styles["body"]))
            else:
                # Fallback if blocks is empty: split text before and after diagram
                clean_t = trans_text
                split_patterns = ["चित्र 1.1", "छवि 1. 1", "छवि 1.1", "पारंपरिक पदानुक्रमित", "प्रबंधकों को उनके"]
                split_pos = -1
                for pat in split_patterns:
                    idx = clean_t.find(pat)
                    if idx != -1:
                        split_pos = idx
                        break
                if split_pos != -1:
                    upper_text = clean_t[:split_pos].strip()
                    lower_text = clean_t[split_pos:].strip()
                else:
                    paras = [p.strip() for p in clean_t.split("\n") if p.strip()]
                    mid = len(paras) // 2
                    upper_text = "\n".join(paras[:mid])
                    lower_text = "\n".join(paras[mid:])

                if upper_text:
                    for line in upper_text.splitlines():
                        if line.strip():
                            upper_story.append(Paragraph(self._clean_text_for_xml(line.strip()), self.styles["body"]))
                if lower_text:
                    for line in lower_text.splitlines():
                        if line.strip():
                            if any(line.strip().startswith(prefix) for prefix in ["चित्र 1.1", "छवि 1. 1", "छवि 1.1"]):
                                lower_story.append(Paragraph(f"<b>{self._clean_text_for_xml(line.strip())}</b>", self.styles["heading"]))
                            else:
                                lower_story.append(Paragraph(self._clean_text_for_xml(line.strip()), self.styles["body"]))

            upper_frame.addFromList(upper_story, canv)
            lower_frame.addFromList(lower_story, canv)

        else:
            # G. Standard book layout with optional sidebox
            has_sb = bool(sidebox_blocks)
            if has_sb:
                sb_x = 48 if is_even else 365
                sb_w = 95
                sb_y0 = min(b.get("bbox", [0, 250])[1] for b in sidebox_blocks)
                sb_y1 = max(b.get("bbox", [0, 0, 0, 380])[3] for b in sidebox_blocks)
                sb_h = max(100, sb_y1 - sb_y0 + 35)

                canv.setStrokeColor(colors.HexColor("#cbd5e1"))
                canv.setFillColor(colors.HexColor("#f8fafc"))
                canv.rect(sb_x, h - sb_y0 - sb_h, sb_w, sb_h, fill=1, stroke=1)
                sb_frame = Frame(sb_x, h - sb_y0 - sb_h, sb_w, sb_h, leftPadding=4, rightPadding=4, topPadding=4, bottomPadding=4)

                sb_story = []
                if sidebox_lbl_blocks:
                    lbl_t = sidebox_lbl_blocks[0].get("translated_text") or sidebox_lbl_blocks[0].get("text", "नोट")
                    sb_story.append(Paragraph(f"<b>{self._clean_text_for_xml(lbl_t)}</b>", self.styles["side_title"]))
                for sb_b in sidebox_blocks:
                    sb_t = sb_b.get("translated_text") or sb_b.get("text", "")
                    sb_story.append(Paragraph(self._clean_text_for_xml(sb_t), self.styles["side_body"]))
                sb_frame.addFromList(sb_story, canv)

                if is_even:
                    frame_x, frame_y, frame_w, frame_h = 168.0, 55.0, max(240.0, w - 204.0), max(300.0, h - 115.0)
                else:
                    frame_x, frame_y, frame_w, frame_h = 36.0, 55.0, max(240.0, w - 180.0), max(300.0, h - 115.0)
            else:
                # Full-width adaptive body frame so dense Indic/Hindi pages (300+ words) never clip
                frame_x, frame_y = 36.0, 50.0
                frame_w = max(260.0, w - 72.0)
                frame_h = max(300.0, h - 110.0)

            main_frame = Frame(
                frame_x,
                frame_y,
                frame_w,
                frame_h,
                leftPadding=0,
                rightPadding=0,
                topPadding=0,
                bottomPadding=0,
            )

            # Collect typed paragraph specs first so we can auto-fit font size without clipping
            story_specs: List[Tuple[str, str]] = []
            if blocks:
                for b in blocks:
                    b_type = b.get("block_type")
                    t = (b.get("translated_text") or b.get("text", "")).strip()
                    if not t or b_type in ("header", "page_number", "side_box", "side_box_label"):
                        continue
                    if b_type == "heading":
                        story_specs.append(("heading", f"<b>{self._clean_text_for_xml(t)}</b>"))
                    elif b_type == "bullet_item":
                        clean_t = re.sub(r"^[•\-*]\s*", "", t)
                        story_specs.append(("bullet", f"• {self._clean_text_for_xml(clean_t)}"))
                    else:
                        story_specs.append(("body", self._clean_text_for_xml(t)))
            else:
                for line in trans_text.splitlines():
                    l_str = line.strip()
                    if not l_str:
                        continue
                    if re.match(r"^\d+(\.\s*\d+)+", l_str):
                        story_specs.append(("heading", f"<b>{self._clean_text_for_xml(l_str)}</b>"))
                    elif l_str.startswith("•") or l_str.startswith("-"):
                        clean_l = re.sub(r"^[•\-*]\s*", "", l_str)
                        story_specs.append(("bullet", f"• {self._clean_text_for_xml(clean_l)}"))
                    else:
                        story_specs.append(("body", self._clean_text_for_xml(l_str)))

            # Auto-fit font scale (1.0 -> 0.55) so 100% of paragraphs fit cleanly inside frame_h
            chosen_story: List[Paragraph] = []
            for scale in (1.0, 0.92, 0.85, 0.78, 0.72, 0.65, 0.58, 0.52):
                cand_story: List[Paragraph] = []
                total_h = 0.0
                for kind, markup in story_specs:
                    base_st = self.styles[kind]
                    if scale == 1.0:
                        st_use = base_st
                    else:
                        fs = max(5.2, round(base_st.fontSize * scale, 2))
                        ld = max(6.4, round(base_st.leading * scale, 2))
                        st_use = ParagraphStyle(
                            f"{base_st.name}_s{scale}",
                            parent=base_st,
                            fontSize=fs,
                            leading=ld,
                            spaceBefore=round(base_st.spaceBefore * scale, 2),
                            spaceAfter=round(base_st.spaceAfter * scale, 2),
                        )
                    p_obj = Paragraph(markup, st_use)
                    _, ph = p_obj.wrap(frame_w, frame_h)
                    total_h += ph + st_use.spaceBefore + st_use.spaceAfter
                    cand_story.append(p_obj)
                chosen_story = cand_story
                if total_h <= frame_h:
                    break

            main_frame.addFromList(chosen_story, canv)

        canv.showPage()
        canv.save()

        # 3. Read overlay and check word counts
        overlay_buf.seek(0)
        overlay_reader = pypdf.PdfReader(overlay_buf)
        overlay_page = overlay_reader.pages[0]

        drawn_words = len(overlay_page.extract_text().split())
        pct = (drawn_words / expected_words * 100.0) if expected_words > 0 else 100.0

        # Merge overlay onto base page
        merged_page = writer.add_page(base_p_obj)
        merged_page.merge_page(overlay_page)

        return drawn_words, pct
