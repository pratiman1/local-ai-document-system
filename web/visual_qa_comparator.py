"""
web/visual_qa_comparator.py
---------------------------
Phase 4: Visual Side-by-Side Page & Translated Picture Human QA Comparator
with Fast (<2s) Single-Image Human-Verified Label Override & Re-Render.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import pymupdf

from exporters.image_text_translator import translate_image_bytes


def render_pdf_page_png_bytes(pdf_bytes: bytes, page_number: int, *, dpi: int = 110) -> Optional[bytes]:
    """Renders a single 1-indexed PDF page to PNG bytes for side-by-side visual QA."""
    if not pdf_bytes:
        return None
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    try:
        idx = max(0, min(len(doc) - 1, int(page_number) - 1))
        if len(doc) == 0:
            return None
        pix = doc[idx].get_pixmap(dpi=dpi, alpha=False)
        return pix.tobytes("png")
    finally:
        doc.close()


def extract_pdf_page_images_for_qa(pdf_bytes: bytes, page_number: int) -> List[Dict[str, Any]]:
    """Extracts embedded images (`xref`, `width`, `height`, `bytes`) on a 1-indexed PDF page."""
    if not pdf_bytes:
        return []
    out: List[Dict[str, Any]] = []
    seen_xrefs = set()
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    try:
        idx = max(0, min(len(doc) - 1, int(page_number) - 1))
        if len(doc) == 0:
            return []
        for img_info in doc[idx].get_images(full=True):
            xref = int(img_info[0])
            if xref in seen_xrefs:
                continue
            seen_xrefs.add(xref)
            base = doc.extract_image(xref)
            if not base or not base.get("image"):
                continue
            out.append({
                "xref": xref,
                "width": int(base.get("width", 0)),
                "height": int(base.get("height", 0)),
                "ext": str(base.get("ext", "png")),
                "bytes": bytes(base["image"]),
            })
    finally:
        doc.close()
    return out


def rerender_single_pdf_image_with_overrides(
    orig_pdf_bytes: bytes,
    trans_pdf_bytes: bytes,
    *,
    page_number: int,
    xref: int,
    source_lang: str,
    target_lang: str,
    translate_texts_fn: Callable[[List[str]], List[str]],
    label_overrides: Dict[int, str],
    glossary: Optional[Dict[str, str]] = None,
    ocr_boxes_fn: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    """
    Re-renders ONLY a single embedded picture (`xref`) on `page_number` using human-verified
    `label_overrides` and injects it back into `trans_pdf_bytes` in-place (<2s, zero full-book re-run).
    """
    t0 = time.perf_counter()
    orig_list = extract_pdf_page_images_for_qa(orig_pdf_bytes, page_number)
    src_img = None
    orig_pos = -1
    for i, im in enumerate(orig_list):
        if int(im["xref"]) == int(xref):
            src_img = im
            orig_pos = i
            break
    if src_img is None:
        return {"ok": False, "error": f"Image xref={xref} not found on page {page_number}.", "elapsed_ms": 0.0}

    tr_img = translate_image_bytes(
        src_img["bytes"],
        translate_texts_fn=translate_texts_fn,
        source_lang=source_lang,
        target_lang=target_lang,
        glossary=glossary,
        label_overrides=label_overrides,
        ocr_boxes_fn=ocr_boxes_fn,
    )
    if not tr_img.get("changed"):
        return {
            "ok": False,
            "error": "No label changes applied.",
            "labels": tr_img.get("labels", []),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    doc = pymupdf.open(stream=trans_pdf_bytes, filetype="pdf")
    try:
        idx = max(0, min(len(doc) - 1, int(page_number) - 1))
        page = doc[idx]
        # Resolve target xref: PDF garbage-collection during export can renumber xrefs,
        # so fall back to matching positional image order on the translated page.
        page_xrefs: List[int] = []
        for info in page.get_images(full=True):
            ix = int(info[0])
            if ix not in page_xrefs and doc.xref_is_image(ix):
                page_xrefs.append(ix)
        target_xref = int(xref) if (int(xref) in page_xrefs and doc.xref_is_image(int(xref))) else None
        if target_xref is None and 0 <= orig_pos < len(page_xrefs):
            target_xref = page_xrefs[orig_pos]
        if target_xref is None:
            return {
                "ok": False,
                "error": f"No matching image found on translated page {page_number} for xref={xref}.",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        # Replace exact xref in-place preserving original coordinates, DPI & aspect ratio
        page.replace_image(target_xref, stream=tr_img["bytes"])
        updated_pdf = doc.tobytes(garbage=3, deflate=True, clean=True)
    finally:
        doc.close()

    return {
        "ok": True,
        "pdf_bytes": updated_pdf,
        "translated_img_bytes": tr_img["bytes"],
        "labels": tr_img.get("labels", []),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def render_visual_page_and_image_qa_panel(
    st: Any,
    *,
    orig_pdf_bytes: bytes,
    trans_pdf_bytes: bytes,
    total_pages: int,
    source_lang: str,
    target_lang: str,
    key_prefix: str,
    on_pdf_updated: Optional[Callable[[bytes], None]] = None,
    translate_texts_fn: Optional[Callable[[List[str]], List[str]]] = None,
    glossary: Optional[Dict[str, str]] = None,
) -> None:
    """Renders Side-by-Side Page Comparator + Single-Image Human Label Editor in Streamlit."""
    pg_num = int(
        st.number_input(
            "Inspect Page #",
            min_value=1,
            max_value=max(1, int(total_pages)),
            value=1,
            step=1,
            key=f"{key_prefix}_vqa_page",
        )
    )
    c1, c2 = st.columns(2)
    orig_png = render_pdf_page_png_bytes(orig_pdf_bytes, pg_num)
    trans_png = render_pdf_page_png_bytes(trans_pdf_bytes, pg_num)
    with c1:
        st.caption(f"Original Page {pg_num} ({source_lang.upper()})")
        if orig_png:
            st.image(orig_png, width="stretch")
    with c2:
        st.caption(f"Translated Page {pg_num} ({target_lang.upper()})")
        if trans_png:
            st.image(trans_png, width="stretch")

    imgs = extract_pdf_page_images_for_qa(orig_pdf_bytes, pg_num)
    if not imgs:
        st.caption("No embedded pictures detected on this page.")
        return

    st.markdown(f"**Embedded Pictures on Page {pg_num} ({len(imgs)} found):**")
    chosen_xref = st.selectbox(
        "Select Picture to Edit Labels",
        options=[im["xref"] for im in imgs],
        format_func=lambda xr: next(
            f"Image xref={im['xref']} ({im['width']}×{im['height']} px)" for im in imgs if im["xref"] == xr
        ),
        key=f"{key_prefix}_vqa_xref_{pg_num}",
    )
    override_idx = int(
        st.number_input("Label Index (0-based)", min_value=0, max_value=50, value=0, key=f"{key_prefix}_vqa_lidx_{pg_num}")
    )
    override_txt = st.text_input(
        "Human-Verified Label Text (Locks & Re-Renders Only This Image)",
        value="",
        key=f"{key_prefix}_vqa_ltxt_{pg_num}",
    )
    if st.button(
        "✅ Lock & Re-Render This Image (<2s)",
        type="primary",
        key=f"{key_prefix}_vqa_rerender_btn_{pg_num}",
        disabled=(not override_txt.strip() or translate_texts_fn is None),
    ):
        rr = rerender_single_pdf_image_with_overrides(
            orig_pdf_bytes,
            trans_pdf_bytes,
            page_number=pg_num,
            xref=int(chosen_xref),
            source_lang=source_lang,
            target_lang=target_lang,
            translate_texts_fn=translate_texts_fn,
            label_overrides={override_idx: override_txt.strip()},
            glossary=glossary,
        )
        if rr.get("ok"):
            if on_pdf_updated is not None:
                on_pdf_updated(rr["pdf_bytes"])
            st.success(f"✅ Re-rendered image xref={chosen_xref} in {rr['elapsed_ms']} ms (Human Verified)!")
            st.rerun()
        else:
            st.warning(rr.get("error") or "Could not re-render image.")
