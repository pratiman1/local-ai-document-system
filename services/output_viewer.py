"""
services/output_viewer.py
-------------------------
CPU-VPS-safe Universal Pre-Download Output Viewer.

Renders any generated output artifact directly in the browser BEFORE downloading:
  - `.pdf`       : Lazy single-page PyMuPDF PNG rasterization (1 page at a time, capped pixels)
  - `.docx`      : Stdlib OOXML paragraph & heading preview + embedded image count
  - `.xlsx`      : Stdlib OOXML table row preview (up to 100 rows)
  - `.pptx`      : Per-slide text preview + image count
  - `.epub`      : Per-chapter text preview + image count
  - `.html`/`.htm`: HTML preview payload
  - `.png`/`.jpg`: Direct image bytes preview
  - `.txt`/`.md`/`.json`: Paginated text / structured JSON preview

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import html as html_lib
import io
import json
import re
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from xml.etree import ElementTree as ET

import pymupdf

MAX_PREVIEW_DIM_PX = 1800
_IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp"})
_HTML_TAG_RE = re.compile(r"<[^>]+>")


def _clamp_dpi(dpi: int) -> int:
    return max(72, min(220, int(dpi or 130)))


def render_pdf_page_preview_png(
    pdf_bytes: bytes,
    *,
    page_number: int = 1,
    dpi: int = 130,
    max_dim_px: int = MAX_PREVIEW_DIM_PX,
) -> Dict[str, Any]:
    """
    Lazily rasterizes ONLY the single requested PDF page to PNG bytes so CPU VPS RAM stays tiny.
    Clamps out-of-range page numbers safely and caps max pixel dimension.
    """
    if not pdf_bytes:
        return {
            "png_bytes": b"",
            "page_number": 1,
            "page_count": 0,
            "width_px": 0,
            "height_px": 0,
            "page_text": "",
        }

    safe_dpi = _clamp_dpi(dpi)
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        total = len(doc)
        if total == 0:
            return {
                "png_bytes": b"",
                "page_number": 1,
                "page_count": 0,
                "width_px": 0,
                "height_px": 0,
                "page_text": "",
            }
        idx = max(0, min(total - 1, int(page_number) - 1))
        page = doc[idx]
        rect = page.rect
        scale = safe_dpi / 72.0
        est_max = max(rect.width * scale, rect.height * scale, 1.0)
        if est_max > max_dim_px:
            scale *= max_dim_px / est_max
        pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
        return {
            "png_bytes": pix.tobytes("png"),
            "page_number": idx + 1,
            "page_count": total,
            "width_px": int(pix.width),
            "height_px": int(pix.height),
            "page_text": (page.get_text("text") or "").strip(),
        }


def _extract_docx_preview(file_bytes: bytes) -> Dict[str, Any]:
    paragraphs: List[str] = []
    image_count = 0
    with zipfile.ZipFile(io.BytesIO(file_bytes), "r") as zf:
        for name in zf.namelist():
            if name.startswith("word/media/"):
                image_count += 1
        if "word/document.xml" in zf.namelist():
            root = ET.fromstring(zf.read("word/document.xml"))
            for elem in root.iter():
                if elem.tag.endswith("}p"):
                    runs = [t.text or "" for t in elem.iter() if t.tag.endswith("}t")]
                    txt = "".join(runs).strip()
                    if txt:
                        paragraphs.append(txt)
    return {
        "kind": "docx",
        "page_count": max(1, (len(paragraphs) + 14) // 15),
        "paragraphs": paragraphs,
        "image_count": image_count,
        "text_preview": "\n\n".join(paragraphs),
    }


def _extract_xlsx_preview(file_bytes: bytes, *, max_rows: int = 100) -> Dict[str, Any]:
    shared: List[str] = []
    rows: List[List[str]] = []
    with zipfile.ZipFile(io.BytesIO(file_bytes), "r") as zf:
        names = set(zf.namelist())
        if "xl/sharedStrings.xml" in names:
            ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in ss_root.iter():
                if si.tag.endswith("}si"):
                    parts = [t.text or "" for t in si.iter() if t.tag.endswith("}t")]
                    shared.append("".join(parts))

        sheet_names = sorted(
            n for n in names if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n)
        )
        if sheet_names:
            sh_root = ET.fromstring(zf.read(sheet_names[0]))
            for row_el in sh_root.iter():
                if not row_el.tag.endswith("}row"):
                    continue
                if len(rows) >= max_rows:
                    break
                cur_row: List[str] = []
                for c_el in row_el:
                    if not c_el.tag.endswith("}c"):
                        continue
                    c_type = c_el.attrib.get("t", "")
                    val = ""
                    if c_type == "s":
                        v_el = next((ch for ch in c_el if ch.tag.endswith("}v")), None)
                        if v_el is not None and v_el.text and v_el.text.isdigit():
                            s_idx = int(v_el.text)
                            if 0 <= s_idx < len(shared):
                                val = shared[s_idx]
                    elif c_type == "inlineStr":
                        val = "".join(t.text or "" for t in c_el.iter() if t.tag.endswith("}t"))
                    else:
                        v_el = next((ch for ch in c_el if ch.tag.endswith("}v")), None)
                        if v_el is not None and v_el.text:
                            val = v_el.text
                    cur_row.append(val)
                if any(cell.strip() for cell in cur_row):
                    rows.append(cur_row)

    headers = rows[0] if rows else []
    data_rows = rows[1:] if len(rows) > 1 else []
    return {
        "kind": "xlsx",
        "page_count": 1,
        "headers": headers,
        "rows": data_rows,
        "total_rows_previewed": len(data_rows),
        "text_preview": "\n".join(" | ".join(r) for r in rows[:40]),
    }


def _extract_pptx_preview(file_bytes: bytes, *, page_number: int = 1) -> Dict[str, Any]:
    slides: List[str] = []
    image_count = 0
    with zipfile.ZipFile(io.BytesIO(file_bytes), "r") as zf:
        names = zf.namelist()
        image_count = sum(1 for n in names if n.startswith("ppt/media/"))
        slide_files = sorted(
            [n for n in names if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)],
            key=lambda s: int(re.search(r"(\d+)\.xml$", s).group(1)),  # type: ignore[union-attr]
        )
        for sf in slide_files:
            root = ET.fromstring(zf.read(sf))
            lines = [
                "".join(t.text or "" for t in p.iter() if t.tag.endswith("}t")).strip()
                for p in root.iter()
                if p.tag.endswith("}p")
            ]
            slides.append("\n".join(ln for ln in lines if ln))

    total = max(1, len(slides))
    idx = max(0, min(total - 1, int(page_number) - 1))
    return {
        "kind": "pptx",
        "page_number": idx + 1,
        "page_count": total,
        "image_count": image_count,
        "text_preview": slides[idx] if slides else "",
        "all_slides": slides,
    }


def _extract_epub_preview(file_bytes: bytes, *, page_number: int = 1) -> Dict[str, Any]:
    chapters: List[str] = []
    image_count = 0
    with zipfile.ZipFile(io.BytesIO(file_bytes), "r") as zf:
        for name in sorted(zf.namelist()):
            low = name.lower()
            if any(low.endswith(ext) for ext in (".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg")):
                image_count += 1
            elif low.endswith((".xhtml", ".html", ".htm")):
                raw = zf.read(name).decode("utf-8", errors="replace")
                plain = html_lib.unescape(_HTML_TAG_RE.sub(" ", raw))
                plain = re.sub(r"[ \t]{2,}", " ", plain).strip()
                if plain:
                    chapters.append(plain)
    total = max(1, len(chapters))
    idx = max(0, min(total - 1, int(page_number) - 1))
    return {
        "kind": "epub",
        "page_number": idx + 1,
        "page_count": total,
        "image_count": image_count,
        "text_preview": chapters[idx] if chapters else "",
    }


def get_output_preview_metadata(file_bytes: bytes, filename: str) -> Dict[str, Any]:
    """Quick lightweight metadata probe for any generated output artifact."""
    ext = Path(filename or "output.pdf").suffix.lower() or ".pdf"
    size_kb = round(len(file_bytes or b"") / 1024.0, 1)
    page_count = 1
    supports_visual = ext in (".pdf", ".png", ".jpg", ".jpeg", ".webp", ".html", ".htm")
    try:
        if ext == ".pdf" and file_bytes:
            with pymupdf.open(stream=file_bytes, filetype="pdf") as doc:
                page_count = max(1, len(doc))
        elif ext == ".json" and file_bytes:
            data = json.loads(file_bytes.decode("utf-8", errors="replace"))
            if isinstance(data, dict) and isinstance(data.get("pages"), list):
                page_count = max(1, len(data["pages"]))
        elif ext == ".pptx" and file_bytes:
            with zipfile.ZipFile(io.BytesIO(file_bytes), "r") as zf:
                page_count = max(
                    1, sum(1 for n in zf.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", n))
                )
    except Exception:
        page_count = 1
    return {
        "format_ext": ext,
        "page_count": page_count,
        "size_kb": size_kb,
        "supports_visual_pages": supports_visual,
    }


# An uploaded page is shown in a frame that can reach the app, so nothing in it may run or load from outside.
_NO_SCRIPTS = (
    '<meta http-equiv="Content-Security-Policy" '
    'content="default-src \'none\'; style-src \'unsafe-inline\'; img-src data:; font-src data:">'
)


def extract_structured_preview(
    file_bytes: bytes,
    filename: str,
    *,
    page_number: int = 1,
    dpi: int = 130,
    max_rows: int = 100,
) -> Dict[str, Any]:
    """
    Universal pre-download preview dispatcher for any supported output file format.
    """
    ext = Path(filename or "output.pdf").suffix.lower() or ".pdf"
    meta = get_output_preview_metadata(file_bytes, filename)

    if ext == ".pdf":
        pdf_view = render_pdf_page_preview_png(file_bytes, page_number=page_number, dpi=dpi)
        return {**meta, "kind": "pdf", **pdf_view}

    if ext in _IMAGE_EXTS:
        return {
            **meta,
            "kind": "image",
            "page_number": 1,
            "page_count": 1,
            "png_bytes": file_bytes,
            "text_preview": "",
        }

    if ext == ".docx":
        info = _extract_docx_preview(file_bytes)
        paras = info["paragraphs"]
        per_page = 15
        total_pgs = max(1, (len(paras) + per_page - 1) // per_page)
        idx = max(0, min(total_pgs - 1, int(page_number) - 1))
        chunk = paras[idx * per_page : (idx + 1) * per_page]
        return {
            **meta,
            **info,
            "page_number": idx + 1,
            "page_count": total_pgs,
            "page_paragraphs": chunk,
            "text_preview": "\n\n".join(chunk),
        }

    if ext == ".xlsx":
        return {**meta, **_extract_xlsx_preview(file_bytes, max_rows=max_rows), "page_number": 1}

    if ext == ".pptx":
        return {**meta, **_extract_pptx_preview(file_bytes, page_number=page_number)}

    if ext == ".epub":
        return {**meta, **_extract_epub_preview(file_bytes, page_number=page_number)}

    if ext in (".html", ".htm"):
        raw_html = (file_bytes or b"").decode("utf-8", errors="replace")
        return {
            **meta,
            "kind": "html",
            "page_number": 1,
            "page_count": 1,
            "html": _NO_SCRIPTS + raw_html,
            "text_preview": raw_html[:4000],
        }

    if ext == ".json":
        raw_str = (file_bytes or b"").decode("utf-8", errors="replace")
        try:
            obj = json.loads(raw_str)
            if isinstance(obj, dict) and isinstance(obj.get("pages"), list) and obj["pages"]:
                pages = obj["pages"]
                total_pgs = len(pages)
                idx = max(0, min(total_pgs - 1, int(page_number) - 1))
                pg = pages[idx]
                txt = str(pg.get("translated_text") or pg.get("original_text") or "")
                return {
                    **meta,
                    "kind": "json_book",
                    "page_number": idx + 1,
                    "page_count": total_pgs,
                    "text_preview": txt,
                }
        except Exception:
            pass
        return {**meta, "kind": "text", "page_number": 1, "page_count": 1, "text_preview": raw_str[:8000]}

    # .txt / .md / fallback
    raw_txt = (file_bytes or b"").decode("utf-8", errors="replace")
    return {
        **meta,
        "kind": "markdown" if ext == ".md" else "text",
        "page_number": 1,
        "page_count": 1,
        "text_preview": raw_txt[:12000],
    }


def extract_editable_pages_from_bytes(file_bytes: bytes, filename: str) -> List[Dict[str, Any]]:
    """
    Extracts a lightweight list of `{page_number, original_text, translated_text}` dicts
    from a standalone saved file so Book Library files can also use the HITL Prompt Refiner.
    """
    ext = Path(filename or "output.pdf").suffix.lower() or ".pdf"
    if ext == ".pdf" and file_bytes:
        pages: List[Dict[str, Any]] = []
        with pymupdf.open(stream=file_bytes, filetype="pdf") as doc:
            for i, pg in enumerate(doc, start=1):
                txt = (pg.get_text("text") or "").strip()
                pages.append({"page_number": i, "original_text": txt, "translated_text": txt})
        return pages
    if ext == ".json" and file_bytes:
        try:
            obj = json.loads(file_bytes.decode("utf-8", errors="replace"))
            if isinstance(obj, dict) and isinstance(obj.get("pages"), list):
                return [dict(p) for p in obj["pages"]]
        except Exception:
            pass
    if ext == ".docx" and file_bytes:
        info = _extract_docx_preview(file_bytes)
        txt = info["text_preview"]
        return [{"page_number": 1, "original_text": txt, "translated_text": txt}]
    if ext == ".pptx" and file_bytes:
        info = _extract_pptx_preview(file_bytes)
        return [
            {"page_number": i, "original_text": s, "translated_text": s}
            for i, s in enumerate(info.get("all_slides") or [""], start=1)
        ]
    txt = (file_bytes or b"").decode("utf-8", errors="replace").strip()
    return [{"page_number": 1, "original_text": txt, "translated_text": txt}]
