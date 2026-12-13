"""
services/book_metadata_scanner.py
---------------------------------
100% Offline Pre-Save Book Metadata Scanner & Dual Duplicate Fingerprinter.

Scans every uploaded book BEFORE saving into Book Library:
  - Extracts Title, Author, ISBN, Page Count, Word Count, Image Count,
    Document Type (Digital PDF / Scanned PDF / DOCX / EPUB / TXT / Image),
    and Detected Source Language.
  - Computes BOTH:
      1. `sha256_hash`: exact byte-level SHA-256 fingerprint.
      2. `text_fingerprint`: SHA-256 of normalized lowercase text (first ~3,000 words)
         so duplicate books are caught even if re-uploaded under a different filename.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import hashlib
import io
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any, Dict, List

from config.languages import SUPPORTED_LANGUAGES
from translation.language_detector import detect_language_from_text

_ISBN_RE = re.compile(r"\b(?:ISBN(?:-1[03])?:?\s*)?((?:97[89][-\s]?)?\d{1,5}[-\s]?\d{1,7}[-\s]?\d{1,7}[-\s]?[\dX])\b", re.IGNORECASE)
_WORD_RE = re.compile(r"[^\s.,!?।॥;:\"'()\[\]{}]+")


def compute_text_fingerprint(text: str) -> str:
    """Computes a normalized text SHA-256 fingerprint (first 3,000 lowercase words)."""
    tokens = [w.lower() for w in _WORD_RE.findall(text or "") if len(w) >= 2][:3000]
    if len(tokens) < 12:
        return ""
    norm = " ".join(tokens)
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _detect_lang_code(sample_text: str) -> str:
    clean = (sample_text or "").strip()
    if len(clean) < 10:
        return "eng"
    try:
        det = detect_language_from_text(clean[:2500])
        code = getattr(det, "language_code", None)
        if code in SUPPORTED_LANGUAGES:
            return str(code)
    except Exception:
        pass
    return "eng"


def _find_isbn(sample_text: str) -> str:
    m = _ISBN_RE.search(sample_text or "")
    if not m:
        return ""
    raw = re.sub(r"[^0-9X]", "", m.group(1).upper())
    return raw if len(raw) in (10, 13) else ""


def scan_uploaded_book_metadata(file_bytes: bytes, filename: str) -> Dict[str, Any]:
    """
    Scans uploaded book bytes before saving to Book Library.
    Never raises on malformed metadata; degrades safely with fallback values.
    """
    raw = bytes(file_bytes or b"")
    clean_name = str(filename or "book.pdf").strip()
    ext = Path(clean_name).suffix.lower() or ".bin"
    sha256_hash = hashlib.sha256(raw).hexdigest()

    title = Path(clean_name).stem.replace("_", " ").replace("-", " ").strip() or "Untitled Book"
    author = ""
    isbn = ""
    doc_type = ext.lstrip(".").upper() or "FILE"
    page_count = 0
    word_count = 0
    image_count = 0
    sample_chunks: List[str] = []
    extra_meta: Dict[str, Any] = {}

    try:
        if ext == ".pdf":
            import fitz  # PyMuPDF
            doc = fitz.open(stream=raw, filetype="pdf")
            try:
                page_count = len(doc)
                pdf_meta = doc.metadata or {}
                if (pdf_meta.get("title") or "").strip():
                    title = str(pdf_meta["title"]).strip()[:180]
                if (pdf_meta.get("author") or "").strip():
                    author = str(pdf_meta["author"]).strip()[:140]
                if (pdf_meta.get("subject") or "").strip():
                    extra_meta["subject"] = str(pdf_meta["subject"]).strip()[:200]
                text_chars = 0
                for idx, pg in enumerate(doc):
                    txt = (pg.get_text("text") or "").strip()
                    text_chars += len(txt)
                    word_count += len(_WORD_RE.findall(txt))
                    if idx < 12 and txt:
                        sample_chunks.append(txt)
                    try:
                        image_count += len(pg.get_images(full=False))
                    except Exception:
                        pass
                avg_chars = text_chars / float(max(1, page_count))
                doc_type = "Digital PDF" if avg_chars >= 40.0 else "Scanned PDF"
            finally:
                doc.close()

        elif ext == ".docx":
            doc_type = "DOCX"
            with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
                names = set(zf.namelist())
                image_count = sum(1 for n in names if n.startswith("word/media/"))
                if "docProps/core.xml" in names:
                    try:
                        croot = ET.fromstring(zf.read("docProps/core.xml"))
                        for elem in croot.iter():
                            tag_l = elem.tag.lower()
                            if tag_l.endswith("}title") and (elem.text or "").strip():
                                title = elem.text.strip()[:180]
                            elif tag_l.endswith("}creator") and (elem.text or "").strip():
                                author = elem.text.strip()[:140]
                    except Exception:
                        pass
                if "word/document.xml" in names:
                    droot = ET.fromstring(zf.read("word/document.xml"))
                    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
                    paras = []
                    for p in droot.findall(".//w:p", ns):
                        txt = "".join(t.text or "" for t in p.findall(".//w:t", ns)).strip()
                        if txt:
                            paras.append(txt)
                    full_t = "\n".join(paras)
                    word_count = len(_WORD_RE.findall(full_t))
                    page_count = max(1, (word_count + 299) // 300)
                    sample_chunks.append(full_t[:15000])

        elif ext == ".epub":
            doc_type = "EPUB"
            with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
                names = sorted(zf.namelist())
                image_count = sum(
                    1 for n in names if Path(n).suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".gif", ".svg")
                )
                for fn in names:
                    low = fn.lower()
                    if low.endswith(".opf"):
                        try:
                            opfr = ET.fromstring(zf.read(fn))
                            for elem in opfr.iter():
                                tl = elem.tag.lower()
                                if tl.endswith("}title") and (elem.text or "").strip():
                                    title = elem.text.strip()[:180]
                                elif tl.endswith("}creator") and (elem.text or "").strip():
                                    author = elem.text.strip()[:140]
                                elif tl.endswith("}identifier") and (elem.text or "").strip() and not isbn:
                                    isbn = _find_isbn(elem.text.strip())
                        except Exception:
                            pass
                    elif low.endswith((".xhtml", ".html", ".htm")) and "nav" not in low:
                        page_count += 1
                        body = zf.read(fn).decode("utf-8", errors="replace")
                        plain = re.sub(r"<[^>]+>", " ", body)
                        word_count += len(_WORD_RE.findall(plain))
                        if len(sample_chunks) < 10:
                            sample_chunks.append(plain[:3000])

        elif ext in (".txt", ".md", ".html", ".htm"):
            doc_type = ext.lstrip(".").upper()
            txt = raw.decode("utf-8", errors="replace")
            if ext in (".html", ".htm"):
                txt = re.sub(r"<[^>]+>", " ", txt)
            word_count = len(_WORD_RE.findall(txt))
            page_count = max(1, (word_count + 299) // 300)
            sample_chunks.append(txt[:15000])

        elif ext in (".png", ".jpg", ".jpeg", ".webp", ".tiff", ".bmp"):
            doc_type = "Image"
            page_count = 1
            image_count = 1

    except Exception as exc:
        extra_meta["scan_warning"] = f"Partial scan ({type(exc).__name__})"

    combined_sample = "\n".join(sample_chunks)
    if not isbn:
        isbn = _find_isbn(combined_sample[:5000])
    detected_lang = _detect_lang_code(combined_sample)
    text_fp = compute_text_fingerprint(combined_sample)

    return {
        "original_filename": clean_name,
        "file_ext": ext,
        "size_bytes": len(raw),
        "sha256_hash": sha256_hash,
        "text_fingerprint": text_fp,
        "title": title,
        "author": author,
        "isbn": isbn,
        "doc_type": doc_type,
        "source_lang": detected_lang,
        "page_count": int(page_count),
        "word_count": int(word_count),
        "image_count": int(image_count),
        "extra_metadata": extra_meta,
    }
