"""
nyayaflow/vernacular_annexure.py
--------------------------------
Module 4: Bilingual & Vernacular Support for High Court Appeals.
  - Vernacular-to-English OCR extraction (Hindi, Marathi, Tamil, Telugu, Bengali, Gujarati,
    Kannada, Malayalam, Punjabi, Urdu) for FIRs, land records (7/12, Khatauni), and
    lower-court orders via existing `HybridPageRouter` / Tesseract CLI.
  - "True Translated Copy" High Court Appeal Annexure PDF generator with formal exhibit
    numbering (`ANNEXURE P-1`), original metadata block, continuous pagination, and
    signed Translator & Advocate Certification footer.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import html as html_lib
from datetime import date
from typing import Any, Callable, Dict, List, Optional, Sequence

import pymupdf

from config.languages import SUPPORTED_LANGUAGES


def extract_vernacular_text_from_pdf_or_image(
    file_bytes: bytes,
    filename: str,
    *,
    source_lang: str = "hin",
) -> List[Dict[str, Any]]:
    """
    Extracts vernacular text page-by-page from an uploaded FIR, land record, or lower-court
    order (`.pdf`, `.png`, `.jpg`) reusing the existing headless parser.
    """
    from extractors.universal_parser import parse_document_to_pages

    parsed = parse_document_to_pages(file_bytes, filename, prefer_docling=False)
    pages_out: List[Dict[str, Any]] = []
    for idx, pg in enumerate(parsed.get("pages") or [], start=1):
        txt = str(pg.get("cleaned_text") or pg.get("text") or "").strip()
        pages_out.append({"page_number": int(pg.get("page_number", idx)), "source_text": txt})
    return pages_out


def generate_true_translated_copy_pdf(
    *,
    english_pages: Sequence[str],
    annexure_label: str = "ANNEXURE P-1",
    document_title: str = "FIRST INFORMATION REPORT / LOWER COURT ORDER",
    source_lang: str = "hin",
    case_caption: str = "",
    original_ref_no: str = "",
    advocate_name: str = "Advocate for the Petitioner",
    certification_date: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Generates a High Court Appeal-ready **"TRUE TRANSLATED COPY"** Annexure PDF with:
      - Bold centered `ANNEXURE P-1` + `TRUE TRANSLATED COPY` header
      - Source document reference & language metadata
      - Clean double-spaced legal English body with continuous pagination
      - Mandatory Translator / Advocate Verification & Certification block on the final page
    """
    lang_info = SUPPORTED_LANGUAGES.get((source_lang or "hin").strip().lower())
    lang_name = lang_info.name if lang_info else source_lang.upper()
    cert_date = certification_date or date.today().isoformat()
    pages_list = [str(p or "").strip() for p in english_pages if str(p or "").strip()]
    if not pages_list:
        pages_list = ["(No translated text supplied.)"]

    doc = pymupdf.open()
    total = len(pages_list)
    try:
        for idx, body_txt in enumerate(pages_list, start=1):
            page = doc.new_page(width=595.0, height=842.0)
            header_html = ""
            if idx == 1:
                meta_bits = [f"Translated from: <b>{html_lib.escape(lang_name)}</b> to <b>English</b>"]
                if original_ref_no.strip():
                    meta_bits.append(f"Ref/FIR/Order No.: <b>{html_lib.escape(original_ref_no.strip())}</b>")
                if case_caption.strip():
                    meta_bits.append(f"In Re: <b>{html_lib.escape(case_caption.strip())}</b>")
                header_html = (
                    f"<div style='text-align:right;font-weight:bold;font-size:11pt;margin-bottom:4pt;'>"
                    f"{html_lib.escape(annexure_label.upper())}</div>"
                    f"<div style='text-align:center;font-weight:bold;font-size:12.5pt;text-decoration:underline;margin-bottom:4pt;'>"
                    f"TRUE TRANSLATED COPY</div>"
                    f"<div style='text-align:center;font-weight:bold;font-size:10.5pt;margin-bottom:6pt;'>"
                    f"{html_lib.escape(document_title)}</div>"
                    f"<div style='font-size:9pt;color:#334155;border-top:1px solid #94a3b8;border-bottom:1px solid #94a3b8;"
                    f"padding:4pt 0;margin-bottom:12pt;'>{' &nbsp;|&nbsp; '.join(meta_bits)}</div>"
                )

            paras_html = "".join(
                f"<p style='text-align:justify;line-height:1.65;margin:0 0 8pt 0;text-indent:24pt;'>"
                f"{html_lib.escape(p.strip())}</p>"
                for p in body_txt.split("\n")
                if p.strip()
            )

            cert_html = ""
            if idx == total:
                cert_html = (
                    "<div style='margin-top:20pt;padding-top:10pt;border-top:1.5px solid #1e293b;font-size:9.5pt;'>"
                    "<b>// TRUE TRANSLATED COPY //</b><br/>"
                    f"Certified that the above is a true, faithful, and complete English translation of the original "
                    f"{html_lib.escape(lang_name)} document placed on record.<br/><br/>"
                    f"<div style='display:flex;justify-content:space-between;'>"
                    f"<span>Date: {html_lib.escape(cert_date)}</span>"
                    f"<span><b>{html_lib.escape(advocate_name)}</b></span>"
                    f"</div></div>"
                )

            full_html = f"<div>{header_html}{paras_html}{cert_html}</div>"
            css = "div,p{font-family:serif;font-size:11pt;color:#111827;}"
            page.insert_htmlbox(pymupdf.Rect(54, 48, 541, 790), full_html, css=css, scale_low=0.55)
            page.insert_text(
                (250, 818),
                f"{annexure_label.upper()} — Page {idx} of {total}",
                fontsize=8.5,
                color=(0.35, 0.35, 0.35),
            )

        pdf_bytes = doc.tobytes(deflate=True)
    finally:
        doc.close()

    safe_lbl = "".join(c if c.isalnum() else "_" for c in annexure_label.strip()).strip("_") or "Annexure"
    return {
        "filename": f"{safe_lbl}_True_Translated_Copy.pdf",
        "bytes": pdf_bytes,
        "page_count": total,
        "source_lang": source_lang,
        "annexure_label": annexure_label.upper(),
    }


def translate_vernacular_to_annexure(
    vernacular_pages: Sequence[str],
    *,
    translate_texts_fn: Callable[[List[str]], List[str]],
    annexure_label: str = "ANNEXURE P-1",
    document_title: str = "LOWER COURT ORDER / FIR",
    source_lang: str = "hin",
    case_caption: str = "",
    original_ref_no: str = "",
    advocate_name: str = "Advocate for the Petitioner",
) -> Dict[str, Any]:
    """Translates vernacular pages to legal English and builds the certified Annexure PDF."""
    src_list = [str(p or "").strip() for p in vernacular_pages if str(p or "").strip()]
    english_pages = translate_texts_fn(src_list) if src_list else []
    pdf_res = generate_true_translated_copy_pdf(
        english_pages=english_pages,
        annexure_label=annexure_label,
        document_title=document_title,
        source_lang=source_lang,
        case_caption=case_caption,
        original_ref_no=original_ref_no,
        advocate_name=advocate_name,
    )
    pdf_res["english_pages"] = english_pages
    return pdf_res
