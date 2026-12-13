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


def _detect_script_profile(sample_text: str, lang_code: str) -> str:
    txt = (sample_text or "")[:3000]
    ranges = [
        ("Devanagari", 0x0900, 0x097F),
        ("Bengali", 0x0980, 0x09FF),
        ("Gurmukhi", 0x0A00, 0x0A7F),
        ("Gujarati", 0x0A80, 0x0AFF),
        ("Oriya", 0x0B00, 0x0B7F),
        ("Tamil", 0x0B80, 0x0BFF),
        ("Telugu", 0x0C00, 0x0C7F),
        ("Kannada", 0x0C80, 0x0CFF),
        ("Malayalam", 0x0D00, 0x0D7F),
        ("Perso-Arabic/Urdu", 0x0600, 0x06FF),
    ]
    best_name, best_cnt = "Latin", 0
    for name, lo, hi in ranges:
        cnt = sum(1 for ch in txt if lo <= ord(ch) <= hi)
        if cnt > best_cnt:
            best_name, best_cnt = name, cnt
    if best_cnt >= 10:
        return best_name
    if lang_code in ("urd", "ara"):
        return "Perso-Arabic/Urdu"
    if lang_code in ("hin", "mar", "nep", "san"):
        return "Devanagari"
    return "Latin"


def _classify_content_domain(sample_text: str, doc_type: str, page_count: int) -> str:
    low = (sample_text or "")[:4000].lower()
    legal_hits = sum(
        1 for kw in ("petitioner", "respondent", "affidavit", "section ", "fir ", "court", "hon'ble", "judgment", "plaintiff", "defendant", "vakalatnama")
        if kw in low
    )
    if legal_hits >= 2:
        return "legal_official"
    tech_hits = sum(
        1 for kw in ("theorem", "equation", "algorithm", "figure ", "table ", "abstract", "methodology", "references", "coefficient", "dataset")
        if kw in low
    )
    if tech_hits >= 2:
        return "academic_technical"
    if doc_type in ("EPUB", "Digital PDF", "Scanned PDF", "DOCX") and page_count >= 5:
        return "literary_book"
    if "chapter " in low or "prologue" in low or "preface" in low:
        return "literary_book"
    return "general"


def _infer_dominant_alignment(lang_code: str, domain: str, doc_type: str) -> str:
    if (lang_code or "").lower() in ("urd", "ara"):
        return "right"
    if domain in ("literary_book", "legal_official") or doc_type == "EPUB":
        return "justify"
    return "left"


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
    script_profile = _detect_script_profile(combined_sample, detected_lang)
    content_domain = _classify_content_domain(combined_sample, doc_type, int(page_count))
    dominant_alignment = _infer_dominant_alignment(detected_lang, content_domain, doc_type)
    ram_tier = "vps_light" if int(page_count) >= 60 else "full_literary"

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
        "indic_script_profile": script_profile,
        "content_domain": content_domain,
        "dominant_alignment": dominant_alignment,
        "recommended_ram_tier": ram_tier,
        "extra_metadata": extra_meta,
    }
