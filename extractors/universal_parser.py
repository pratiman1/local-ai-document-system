"""
extractors/universal_parser.py
------------------------------
Phase 6 Universal Multi-Format Intake & Auto-Detection Parser.

Supports: PDF, DOCX, PPTX, XLSX, HTML/HTM, EPUB, PNG, JPG, JPEG.
- Uses Docling (`docling.document_converter.DocumentConverter`) automatically when
  installed on the server, releasing & GC-ing Docling objects immediately after
  parsing so Docling never competes with local IndicTrans2 for RAM.
- Falls back cleanly to PyMuPDF (PDF/images) and Python stdlib XML/HTML parsers
  (DOCX, PPTX, XLSX, HTML, EPUB) with zero external dependencies when Docling is
  not installed.
- 100% free of PySide6 and `ui/` imports.
"""

from __future__ import annotations

import gc
import importlib.util
import io
import re
import tempfile
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from xml.etree import ElementTree as ET

import pymupdf
from PIL import Image

from config.languages import DEFAULT_SOURCE_LANGUAGE, SUPPORTED_LANGUAGES
from config.settings import OCR_MIN_TEXT_CHARS
from services.storage_manager import sanitize_stem
from services.system_monitor import estimate_task_duration_seconds
from translation.language_detector import detect_language_from_text

UNIVERSAL_SUPPORTED_EXTENSIONS: Tuple[str, ...] = (
    ".pdf",
    ".docx",
    ".pptx",
    ".xlsx",
    ".html",
    ".htm",
    ".epub",
    ".png",
    ".jpg",
    ".jpeg",
)

UNIVERSAL_UPLOAD_TYPES: Tuple[str, ...] = tuple(ext.lstrip(".") for ext in UNIVERSAL_SUPPORTED_EXTENSIONS)

_IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg"})


def is_docling_available() -> bool:
    """Returns True if optional `docling` package is installed."""
    return importlib.util.find_spec("docling") is not None


class _HTMLTextParser(HTMLParser):
    """Lightweight stdlib HTML-to-text extractor counting tables and images."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self.parts: List[str] = []
        self.table_count = 0
        self.image_count = 0

    def handle_starttag(self, tag: str, attrs):
        t = tag.lower()
        if t in ("script", "style", "noscript"):
            self._skip_depth += 1
        elif t == "table":
            self.table_count += 1
        elif t == "img":
            self.image_count += 1
        elif t in ("p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article"):
            self.parts.append("\n")

    def handle_endtag(self, tag: str):
        t = tag.lower()
        if t in ("script", "style", "noscript") and self._skip_depth > 0:
            self._skip_depth -= 1
        elif t in ("p", "div", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6"):
            self.parts.append("\n")

    def handle_data(self, data: str):
        if self._skip_depth == 0:
            self.parts.append(data)

    def get_text(self) -> str:
        raw = "".join(self.parts)
        return re.sub(r"\n{3,}", "\n\n", raw).strip()


def _chunk_text_to_pages(text: str, max_chars: int = 2200) -> List[str]:
    """Splits a long linear document into clean paragraph-aligned virtual pages."""
    cleaned = (text or "").strip()
    if not cleaned:
        return [""]
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", cleaned) if p.strip()]
    pages: List[str] = []
    cur: List[str] = []
    cur_len = 0
    for para in paragraphs:
        if cur and cur_len + len(para) > max_chars:
            pages.append("\n\n".join(cur))
            cur = [para]
            cur_len = len(para)
        else:
            cur.append(para)
            cur_len += len(para) + 2
    if cur:
        pages.append("\n\n".join(cur))
    return pages or [cleaned]


def _try_parse_with_docling(file_bytes: bytes, ext: str) -> Optional[Dict[str, Any]]:
    """
    Attempts high-accuracy parsing with Docling if installed, then immediately
    releases Docling converter objects and runs `gc.collect()` to protect RAM.
    """
    if not is_docling_available():
        return None
    converter = None
    result = None
    try:
        from docling.document_converter import DocumentConverter  # type: ignore

        with tempfile.NamedTemporaryFile(suffix=ext, delete=True) as tf:
            tf.write(file_bytes)
            tf.flush()
            converter = DocumentConverter()
            result = converter.convert(tf.name)
            doc_obj = result.document
            md_text = doc_obj.export_to_markdown() if hasattr(doc_obj, "export_to_markdown") else ""
            tables_n = len(getattr(doc_obj, "tables", []) or [])
            pics_n = len(getattr(doc_obj, "pictures", []) or [])
            page_chunks = _chunk_text_to_pages(md_text)
            pages = [
                {
                    "page_number": idx,
                    "text": txt,
                    "cleaned_text": txt,
                    "source": "direct",
                    "confidence": 100.0,
                }
                for idx, txt in enumerate(page_chunks, start=1)
            ]
            return {
                "parser_engine": "docling",
                "pages": pages,
                "table_count": tables_n,
                "image_count": pics_n,
                "needs_ocr": False,
                "scanned_pages": 0,
                "digital_pages": len(pages),
            }
    except Exception:
        return None
    finally:
        result = None
        converter = None
        gc.collect()


def _parse_docx_stdlib(file_bytes: bytes) -> Dict[str, Any]:
    with zipfile.ZipFile(io.BytesIO(file_bytes)) as zf:
        xml_bytes = zf.read("word/document.xml")
        image_count = sum(1 for n in zf.namelist() if n.startswith("word/media/"))
    root = ET.fromstring(xml_bytes)
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    table_count = len(root.findall(".//w:tbl", ns))

    sections: List[str] = []
    cur_paras: List[str] = []
    for elem in root.iter():
        tag = elem.tag.split("}")[-1]
        if tag == "br" and elem.attrib.get(f"{{{ns['w']}}}type") == "page":
            if cur_paras:
                sections.append("\n\n".join(cur_paras))
                cur_paras = []
        elif tag == "p":
            texts = [t.text for t in elem.findall(".//w:t", ns) if t.text]
            joined = "".join(texts).strip()
            if joined:
                cur_paras.append(joined)
    if cur_paras:
        sections.append("\n\n".join(cur_paras))

    if len(sections) <= 1:
        raw_pages = _chunk_text_to_pages(sections[0] if sections else "")
    else:
        raw_pages = sections

    pages = [
        {"page_number": i, "text": txt, "cleaned_text": txt, "source": "direct", "confidence": 100.0}
        for i, txt in enumerate(raw_pages, start=1)
    ]
    return {
        "parser_engine": "stdlib_ooxml",
        "pages": pages,
        "table_count": table_count,
        "image_count": image_count,
        "needs_ocr": False,
        "scanned_pages": 0,
        "digital_pages": len(pages),
    }


def _parse_pptx_stdlib(file_bytes: bytes) -> Dict[str, Any]:
    with zipfile.ZipFile(io.BytesIO(file_bytes)) as zf:
        slide_names = sorted(
            [n for n in zf.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)],
            key=lambda s: int(re.search(r"(\d+)", s).group(1)),
        )
        image_count = sum(1 for n in zf.namelist() if n.startswith("ppt/media/"))
        table_count = 0
        pages: List[Dict[str, Any]] = []
        for idx, sname in enumerate(slide_names, start=1):
            root = ET.fromstring(zf.read(sname))
            texts = [el.text.strip() for el in root.iter() if el.tag.endswith("}t") and el.text and el.text.strip()]
            table_count += sum(1 for el in root.iter() if el.tag.endswith("}tbl"))
            joined = "\n".join(texts).strip()
            pages.append({
                "page_number": idx,
                "text": joined,
                "cleaned_text": joined,
                "source": "direct",
                "confidence": 100.0,
            })
    if not pages:
        pages = [{"page_number": 1, "text": "", "cleaned_text": "", "source": "direct", "confidence": 100.0}]
    return {
        "parser_engine": "stdlib_ooxml",
        "pages": pages,
        "table_count": table_count,
        "image_count": image_count,
        "needs_ocr": False,
        "scanned_pages": 0,
        "digital_pages": len(pages),
    }


def _parse_xlsx_stdlib(file_bytes: bytes) -> Dict[str, Any]:
    with zipfile.ZipFile(io.BytesIO(file_bytes)) as zf:
        shared: List[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            sroot = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in sroot.iter():
                if si.tag.endswith("}si"):
                    t_parts = [t.text for t in si.iter() if t.tag.endswith("}t") and t.text]
                    shared.append("".join(t_parts))
        sheet_names = sorted(
            [n for n in zf.namelist() if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n)],
            key=lambda s: int(re.search(r"(\d+)", s).group(1)),
        )
        image_count = sum(1 for n in zf.namelist() if n.startswith("xl/media/"))
        pages: List[Dict[str, Any]] = []
        for idx, sh in enumerate(sheet_names, start=1):
            root = ET.fromstring(zf.read(sh))
            rows_txt: List[str] = []
            for row in root.iter():
                if not row.tag.endswith("}row"):
                    continue
                vals: List[str] = []
                for c in row:
                    if not c.tag.endswith("}c"):
                        continue
                    c_type = c.attrib.get("t", "")
                    v_el = next((ch for ch in c if ch.tag.endswith("}v")), None)
                    if v_el is not None and v_el.text is not None:
                        if c_type == "s":
                            s_idx = int(v_el.text)
                            vals.append(shared[s_idx] if 0 <= s_idx < len(shared) else v_el.text)
                        else:
                            vals.append(v_el.text)
                if vals:
                    rows_txt.append(" | ".join(vals))
            joined = "\n".join(rows_txt).strip()
            pages.append({
                "page_number": idx,
                "text": joined,
                "cleaned_text": joined,
                "source": "direct",
                "confidence": 100.0,
            })
    if not pages:
        pages = [{"page_number": 1, "text": "", "cleaned_text": "", "source": "direct", "confidence": 100.0}]
    return {
        "parser_engine": "stdlib_ooxml",
        "pages": pages,
        "table_count": len(pages),
        "image_count": image_count,
        "needs_ocr": False,
        "scanned_pages": 0,
        "digital_pages": len(pages),
    }


def _parse_html_stdlib(file_bytes: bytes) -> Dict[str, Any]:
    text_raw = file_bytes.decode("utf-8", errors="replace")
    parser = _HTMLTextParser()
    parser.feed(text_raw)
    parser.close()
    chunks = _chunk_text_to_pages(parser.get_text())
    pages = [
        {"page_number": i, "text": txt, "cleaned_text": txt, "source": "direct", "confidence": 100.0}
        for i, txt in enumerate(chunks, start=1)
    ]
    return {
        "parser_engine": "stdlib_html",
        "pages": pages,
        "table_count": parser.table_count,
        "image_count": parser.image_count,
        "needs_ocr": False,
        "scanned_pages": 0,
        "digital_pages": len(pages),
    }


def _parse_epub_stdlib(file_bytes: bytes) -> Dict[str, Any]:
    with zipfile.ZipFile(io.BytesIO(file_bytes)) as zf:
        html_entries = sorted(
            n for n in zf.namelist()
            if n.lower().endswith((".xhtml", ".html", ".htm")) and not n.lower().endswith("nav.xhtml")
        )
        image_count = sum(1 for n in zf.namelist() if n.lower().endswith((".png", ".jpg", ".jpeg", ".gif", ".webp")))
        table_count = 0
        pages: List[Dict[str, Any]] = []
        p_num = 0
        for name in html_entries:
            p = _HTMLTextParser()
            p.feed(zf.read(name).decode("utf-8", errors="replace"))
            p.close()
            table_count += p.table_count
            txt = p.get_text()
            if txt:
                p_num += 1
                pages.append({
                    "page_number": p_num,
                    "text": txt,
                    "cleaned_text": txt,
                    "source": "direct",
                    "confidence": 100.0,
                })
    if not pages:
        pages = [{"page_number": 1, "text": "", "cleaned_text": "", "source": "direct", "confidence": 100.0}]
    return {
        "parser_engine": "stdlib_epub",
        "pages": pages,
        "table_count": table_count,
        "image_count": image_count,
        "needs_ocr": False,
        "scanned_pages": 0,
        "digital_pages": len(pages),
    }


def _parse_pdf_pymupdf(file_bytes: bytes) -> Dict[str, Any]:
    if not file_bytes[:8].startswith(b"%PDF-"):
        raise ValueError("Invalid PDF file (missing %PDF- header).")
    doc = pymupdf.open(stream=file_bytes, filetype="pdf")
    try:
        if doc.is_encrypted:
            raise ValueError("Encrypted PDFs are not supported. Please unlock the PDF first.")
        if len(doc) == 0:
            raise ValueError("Uploaded PDF contains 0 pages.")

        pages: List[Dict[str, Any]] = []
        image_count = 0
        table_count = 0
        scanned_pages = 0
        digital_pages = 0

        for idx in range(len(doc)):
            pg = doc[idx]
            txt = (pg.get_text("text") or "").strip()
            image_count += len(pg.get_images(full=False))
            # Fast table check on first 10 pages to keep analysis snappy on 300p books
            if idx < 10 and hasattr(pg, "find_tables"):
                try:
                    tf = pg.find_tables()
                    table_count += len(getattr(tf, "tables", []) or [])
                except Exception:
                    pass
            is_scanned = len(txt) < OCR_MIN_TEXT_CHARS
            if is_scanned:
                scanned_pages += 1
            else:
                digital_pages += 1
            pages.append({
                "page_number": idx + 1,
                "text": txt,
                "cleaned_text": txt,
                "source": "ocr" if is_scanned else "direct",
                "confidence": 0.0 if is_scanned else 100.0,
            })

        return {
            "parser_engine": "pymupdf",
            "pages": pages,
            "table_count": table_count,
            "image_count": image_count,
            "needs_ocr": scanned_pages > 0,
            "scanned_pages": scanned_pages,
            "digital_pages": digital_pages,
        }
    finally:
        doc.close()


def _parse_image_pillow(file_bytes: bytes) -> Dict[str, Any]:
    try:
        img = Image.open(io.BytesIO(file_bytes))
        img.verify()
    except Exception as exc:
        raise ValueError(f"Invalid image file: {exc}") from exc
    return {
        "parser_engine": "pillow_ocr",
        "pages": [{"page_number": 1, "text": "", "cleaned_text": "", "source": "ocr", "confidence": 0.0}],
        "table_count": 0,
        "image_count": 1,
        "needs_ocr": True,
        "scanned_pages": 1,
        "digital_pages": 0,
    }


def _parse_any_bytes(file_bytes: bytes, filename: str, *, prefer_docling: bool = True) -> Tuple[str, Dict[str, Any]]:
    if not file_bytes:
        raise ValueError("Uploaded file is empty.")
    clean_filename = re.sub(
        r"\s*\(\+\d+\s+more book\(s\)\)\s*$",
        "",
        str(filename or "document.pdf"),
        flags=re.IGNORECASE,
    ).strip() or "document.pdf"
    ext = Path(clean_filename).suffix.lower()
    if not ext and file_bytes[:5] == b"%PDF-":
        ext = ".pdf"
    if ext not in UNIVERSAL_SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. Allowed: {', '.join(UNIVERSAL_UPLOAD_TYPES)}."
        )

    fmt = ext.lstrip(".")
    if fmt == "htm":
        fmt = "html"
    elif fmt == "jpeg":
        fmt = "jpg"

    if ext in _IMAGE_EXTS:
        return fmt, _parse_image_pillow(file_bytes)

    if prefer_docling and ext in (".docx", ".pptx", ".xlsx", ".html", ".htm", ".epub"):
        docling_res = _try_parse_with_docling(file_bytes, ext)
        if docling_res is not None:
            return fmt, docling_res

    if ext == ".pdf":
        return fmt, _parse_pdf_pymupdf(file_bytes)
    if ext == ".docx":
        return fmt, _parse_docx_stdlib(file_bytes)
    if ext == ".pptx":
        return fmt, _parse_pptx_stdlib(file_bytes)
    if ext == ".xlsx":
        return fmt, _parse_xlsx_stdlib(file_bytes)
    if ext in (".html", ".htm"):
        return fmt, _parse_html_stdlib(file_bytes)
    if ext == ".epub":
        return fmt, _parse_epub_stdlib(file_bytes)

    raise ValueError(f"Unsupported file format: {ext}")


def synthesize_reference_pdf_from_pages(pages: List[Dict[str, Any]], output_pdf_path: Path) -> Path:
    """
    Creates a clean A4 reference PDF from parsed text pages for non-PDF inputs
    (DOCX/PPTX/XLSX/HTML/EPUB) so downstream PDF export always has a valid source PDF.
    """
    doc = pymupdf.open()
    try:
        for p in pages:
            pg = doc.new_page(width=595, height=842)
            txt = (p.get("cleaned_text") or p.get("text") or "").strip()
            if txt:
                pg.insert_textbox(pymupdf.Rect(45, 55, 550, 790), txt[:4000], fontsize=10.5)
        output_pdf_path.parent.mkdir(parents=True, exist_ok=True)
        doc.save(str(output_pdf_path), deflate=True)
    finally:
        doc.close()
    return output_pdf_path


def analyze_uploaded_document(
    file_bytes: bytes,
    filename: str,
    *,
    mode: str = "offline",
    prefer_docling: bool = False,
) -> Dict[str, Any]:
    """
    Fast pre-run inspection of any uploaded file (PDF, DOCX, PPTX, XLSX, HTML, EPUB,
    PNG, JPG, JPEG). Auto-detects format, page/section count, OCR requirement, source
    language, table/image count, suggested book context, and estimated duration.
    """
    fmt, parsed = _parse_any_bytes(file_bytes, filename, prefer_docling=prefer_docling)
    pages = parsed["pages"]
    sample_text = "\n\n".join((p.get("text") or "") for p in pages[:5]).strip()

    detected_lang = DEFAULT_SOURCE_LANGUAGE
    detected_conf = 0.0
    detected_script = "Latin"
    if sample_text:
        det = detect_language_from_text(sample_text)
        det_code = getattr(det, "language_code", None) or getattr(det, "lang_code", None)
        if det_code in SUPPORTED_LANGUAGES:
            detected_lang = det_code
        detected_conf = round(float(getattr(det, "confidence", 0.0)), 2)
        detected_script = getattr(det, "script", "Latin") or "Latin"

    suggested_book_ctx = sanitize_stem(Path(filename or "book").stem, default="my_book")
    eta = estimate_task_duration_seconds(
        len(pages),
        mode=mode,
        scanned_ocr=bool(parsed["needs_ocr"]),
    )

    return {
        "file_format": fmt,
        "parser_engine": parsed["parser_engine"],
        "page_count": len(pages),
        "needs_ocr": bool(parsed["needs_ocr"]),
        "scanned_pages": int(parsed["scanned_pages"]),
        "digital_pages": int(parsed["digital_pages"]),
        "detected_source_lang": detected_lang,
        "detected_source_lang_confidence": detected_conf,
        "detected_script": detected_script,
        "table_count": int(parsed["table_count"]),
        "image_count": int(parsed["image_count"]),
        "suggested_book_context": suggested_book_ctx,
        "estimated_time_per_language": eta,
        "docling_available": is_docling_available(),
    }


def parse_document_to_pages(
    file_bytes: bytes,
    filename: str,
    *,
    prefer_docling: bool = True,
) -> Dict[str, Any]:
    """Parses any supported document into normalized page dicts for `run_translation_job()`."""
    fmt, parsed = _parse_any_bytes(file_bytes, filename, prefer_docling=prefer_docling)
    return {"file_format": fmt, **parsed}
