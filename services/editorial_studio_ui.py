"""
services/editorial_studio_ui.py
-------------------------------
ASD-STE100 Streamlit UI for the KLINGUA AI Editorial Book Studio.

All UI text follows ASD-STE100 rules:
  - Simple sentences (max 20 words).
  - Active voice.
  - Present tense.
  - One instruction per sentence.

Sub-views:
  1. Editor (side-by-side paragraph segments, voice/genre/chapter style, translate 1 segment at a time).
  2. Glossary (st.data_editor with 1-to-1 term lock and red failure highlights).
  3. Human Review (Editor Name, Edit %, per-chapter "I read this chapter aloud." gate, chapter notes).
  4. Quality (per-chapter sentence rhythm stats, uniform rhythm warning, Pre-Export QA report).
  5. Export (Transparency Card, Send to Human Editor button, EPUB 3, Bilingual EPUB, PDF, DOCX).

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import streamlit as st

from exporters.epub3_exporter import build_epub3_bytes, validate_epub_bytes
from exporters.format_writers import render_structured_document
from services.editorial_studio import (
    CHAPTER_STYLES,
    GENRE_TEMPERATURES,
    analyze_chapter_rhythm,
    apply_human_edit,
    build_chapters_from_bundle,
    build_transparency_card,
    compute_review_metrics,
    export_ordered_segments,
    get_genre_temperature,
    normalize_glossary_rows,
    run_pre_export_qa,
    segment_chapters_to_records,
    translate_single_segment,
    verify_glossary_on_segment,
)
from services.runtime_secrets import get_runtime_secrets_service
from services.thread_manager import sanitize_error_message


def _extract_uploaded_book_chapters(uploaded_file: Any) -> tuple[List[Dict[str, Any]], str]:
    """Extracts chapters (and original CSS if EPUB) safely from .txt, .md, .pdf, .docx, or .epub."""
    name = str(getattr(uploaded_file, "name", "book.txt") or "book.txt")
    raw = uploaded_file.getvalue()
    ext = Path(name).suffix.lower()
    original_css = ""

    if ext in (".txt", ".md"):
        text = raw.decode("utf-8", errors="replace")
        parts = [c.strip() for c in text.split("\n---\n") if c.strip()]
        if len(parts) <= 1:
            parts = [text]
        return [{"chapter": i, "title": f"Chapter {i}", "text": p} for i, p in enumerate(parts, start=1)], ""

    if ext == ".pdf":
        import fitz  # PyMuPDF
        doc = fitz.open(stream=raw, filetype="pdf")
        chapters: List[Dict[str, Any]] = []
        try:
            for idx, page in enumerate(doc, start=1):
                txt = (page.get_text("text") or "").strip()
                if txt:
                    chapters.append({"chapter": idx, "title": f"Chapter {idx}", "text": txt})
        finally:
            doc.close()
        return chapters, ""

    if ext == ".docx":
        import xml.etree.ElementTree as ET
        with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
            xml_bytes = zf.read("word/document.xml")
        root = ET.fromstring(xml_bytes)
        ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        paras: List[str] = []
        for p in root.findall(".//w:p", ns):
            runs = [t.text or "" for t in p.findall(".//w:t", ns)]
            joined = "".join(runs).strip()
            if joined:
                paras.append(joined)
        return [{"chapter": 1, "title": Path(name).stem, "text": "\n\n".join(paras)}], ""

    if ext == ".epub":
        import re as _re
        with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
            css_parts: List[str] = []
            chapters = []
            ch_idx = 0
            for fn in sorted(zf.namelist()):
                low = fn.lower()
                if low.endswith(".css"):
                    css_parts.append(zf.read(fn).decode("utf-8", errors="replace"))
                elif low.endswith((".xhtml", ".html", ".htm")) and "nav" not in low and "toc" not in low:
                    body = zf.read(fn).decode("utf-8", errors="replace")
                    paras = [
                        _re.sub(r"<[^>]+>", "", m).strip()
                        for m in _re.findall(r"<p\b[^>]*>(.*?)</p>", body, flags=_re.DOTALL | _re.IGNORECASE)
                    ]
                    paras = [p for p in paras if p]
                    if paras:
                        ch_idx += 1
                        chapters.append({"chapter": ch_idx, "title": f"Chapter {ch_idx}", "text": "\n\n".join(paras)})
            original_css = "\n".join(css_parts)
            return chapters, original_css

    return [{"chapter": 1, "title": Path(name).stem, "text": raw.decode("utf-8", errors="replace")}], ""


def _status_badge_md(status: str) -> str:
    return {
        "pending": "⚪ Pending",
        "translated": "🔵 Translated",
        "edited": "🟡 Edited",
        "approved": "🟢 Approved",
        "failed": "🔴 Failed",
    }.get(status, status)


def render_editorial_book_studio(
    *,
    current_user: Any,
    active_bundle: Optional[Dict[str, Any]] = None,
    default_target_lang: str = "hin",
) -> None:
    """Renders the KLINGUA AI Editorial Book Studio using ASD-STE100 UI text."""
    st.subheader("📖 Editorial Book Studio")
    st.caption("Translate each paragraph in order. Edit every chapter. Check quality before export.")

    # Initialize session state keys
    st.session_state.setdefault("segments", [])
    st.session_state.setdefault("editorial_glossary", [])
    st.session_state.setdefault("editorial_chapter_reviews", {})
    st.session_state.setdefault("editorial_chapter_styles", {})
    st.session_state.setdefault("editorial_author_voice", "Clear, natural human voice")
    st.session_state.setdefault("editorial_genre", "Fiction")
    st.session_state.setdefault("editorial_editor_name", getattr(current_user, "full_name", "") or "")
    st.session_state.setdefault("editorial_book_title", "KLINGUA AI Book")
    st.session_state.setdefault("editorial_original_css", "")
    st.session_state.setdefault("editorial_last_engine", "")

    # ---- Top Setup Bar: Load Book + Voice & Genre ----
    with st.container(border=True):
        u1, u2, u3 = st.columns([2.0, 1.4, 1.4])
        with u1:
            up_book = st.file_uploader(
                "Upload a book.",
                type=["txt", "md", "pdf", "docx", "epub"],
                key="ed_book_upload",
            )
        with u2:
            target_lang = st.selectbox(
                "Select a target language.",
                options=["Hindi", "Bengali", "Tamil", "Telugu", "Kannada", "Malayalam", "Gujarati", "Marathi", "Urdu", "English"],
                index=0,
                key="ed_target_lang",
            )
        with u3:
            st.write("")
            if up_book is not None and st.button("Load Uploaded Book", type="primary", use_container_width=True, key="ed_load_up_btn"):
                try:
                    chs, css = _extract_uploaded_book_chapters(up_book)
                    st.session_state["segments"] = segment_chapters_to_records(chs)
                    st.session_state["editorial_book_title"] = Path(up_book.name).stem
                    st.session_state["editorial_original_css"] = css
                    st.session_state["editorial_chapter_reviews"] = {}
                    st.success(f"Loaded {len(st.session_state['segments'])} segment(s).")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Load failed: {sanitize_error_message(exc)}")
            elif active_bundle and st.button("Load Current Translation", use_container_width=True, key="ed_load_bundle_btn"):
                chs = build_chapters_from_bundle(active_bundle)
                st.session_state["segments"] = segment_chapters_to_records(chs)
                st.session_state["editorial_book_title"] = str(active_bundle.get("book_context") or "KLINGUA AI Book")
                st.session_state["editorial_chapter_reviews"] = {}
                st.success(f"Loaded {len(st.session_state['segments'])} segment(s).")
                st.rerun()

        v1, v2, v3 = st.columns([2.2, 1.4, 1.2])
        with v1:
            author_voice = st.text_input(
                "Author Voice",
                value=st.session_state["editorial_author_voice"],
                key="ed_author_voice_in",
            )
            st.session_state["editorial_author_voice"] = author_voice
        with v2:
            genre = st.selectbox(
                "Genre",
                options=list(GENRE_TEMPERATURES.keys()),
                index=list(GENRE_TEMPERATURES.keys()).index(st.session_state["editorial_genre"]),
                key="ed_genre_in",
            )
            st.session_state["editorial_genre"] = genre
        with v3:
            st.metric("Temperature", f"{get_genre_temperature(genre):.2f}")

    segments: List[Dict[str, Any]] = st.session_state["segments"]
    glossary: List[Dict[str, str]] = st.session_state["editorial_glossary"]
    chapter_reviews: Dict[int, Dict[str, Any]] = st.session_state["editorial_chapter_reviews"]
    chapter_styles: Dict[int, str] = st.session_state["editorial_chapter_styles"]
    editor_name: str = st.session_state["editorial_editor_name"]

    t_editor, t_glossary, t_review, t_quality, t_export = st.tabs([
        "1. Editor",
        "2. Glossary",
        "3. Human Review",
        "4. Quality",
        "5. Export",
    ])

    # =========================================================================
    # SUB-TAB 1: EDITOR (Side-by-side segments + Translate 1 segment at a time)
    # =========================================================================
    with t_editor:
        if not segments:
            st.info("Upload a book. Or load your current translation above.")
        else:
            metrics = compute_review_metrics(segments, chapter_reviews, editor_name)
            st.progress(
                metrics["approved_segments"] / max(1, metrics["total_segments"]),
                text=f"Approved segments: {metrics['approved_segments']} / {metrics['total_segments']}",
            )

            chapters = metrics["chapters"]
            c_top1, c_top2, c_top3 = st.columns([1.4, 1.6, 1.4])
            with c_top1:
                sel_ch = st.selectbox("Select a chapter.", options=chapters, key="ed_sel_chapter")
            with c_top2:
                cur_st = chapter_styles.get(sel_ch, "Narrative")
                chosen_style = st.selectbox(
                    "Chapter Style",
                    options=list(CHAPTER_STYLES),
                    index=CHAPTER_STYLES.index(cur_st) if cur_st in CHAPTER_STYLES else 0,
                    key=f"ed_ch_style_{sel_ch}",
                )
                chapter_styles[sel_ch] = chosen_style
            with c_top3:
                st.write("")
                if st.button("Click Translate", type="primary", use_container_width=True, key=f"ed_trans_ch_{sel_ch}"):
                    ch_indices = [i for i, s in enumerate(segments) if int(s["chapter"]) == int(sel_ch)]
                    prog = st.progress(0.0, text="Translate segments in order...")
                    last_eng = ""
                    for pos, seg_i in enumerate(ch_indices, start=1):
                        res = translate_single_segment(
                            segments[seg_i],
                            target_lang=target_lang,
                            author_voice=author_voice,
                            genre=genre,
                            chapter_style=chosen_style,
                            glossary=glossary,
                        )
                        segments[seg_i] = res["segment"]
                        if res["engine_used"]:
                            last_eng = res["engine_used"]
                        prog.progress(pos / max(1, len(ch_indices)), text=f"Translate segment {pos} / {len(ch_indices)}")
                    if last_eng:
                        st.session_state["editorial_last_engine"] = last_eng
                    st.rerun()

            ch_segs = [(i, s) for i, s in enumerate(segments) if int(s["chapter"]) == int(sel_ch)]
            for seg_idx, seg in ch_segs:
                is_failed = seg.get("status") == "failed"
                with st.container(border=True):
                    if is_failed:
                        st.error(f"Segment `{seg['id']}` failed glossary check: " + " ".join(seg.get("glossary_errors") or []))
                    left_col, right_col = st.columns(2)
                    with left_col:
                        st.markdown(f"**`{seg['id']}`** · {_status_badge_md(seg['status'])}")
                        st.write(seg["source"])
                    with right_col:
                        new_val = st.text_area(
                            "Edit this segment.",
                            value=seg.get("target") or "",
                            key=seg["id"],
                            height=110,
                            label_visibility="collapsed",
                        )
                        b_save, b_app = st.columns(2)
                        with b_save:
                            if st.button("Save Edit", key=f"save_{seg['id']}", use_container_width=True):
                                segments[seg_idx] = apply_human_edit(
                                    seg, new_val, editor_name=editor_name, approve=False, glossary=glossary
                                )
                                st.rerun()
                        with b_app:
                            if st.button("Approve", key=f"app_{seg['id']}", use_container_width=True):
                                segments[seg_idx] = apply_human_edit(
                                    seg, new_val, editor_name=editor_name, approve=True, glossary=glossary
                                )
                                st.rerun()

    # =========================================================================
    # SUB-TAB 2: GLOSSARY (st.data_editor + 1-to-1 lock + red failure check)
    # =========================================================================
    with t_glossary:
        st.caption("Lock one source term to one target term. Click Save Glossary.")
        seed_rows = glossary if glossary else [{"source_term": "", "target_term": "", "notes": ""}]
        edited_rows = st.data_editor(
            seed_rows,
            num_rows="dynamic",
            use_container_width=True,
            column_config={
                "source_term": st.column_config.TextColumn("source_term", required=True),
                "target_term": st.column_config.TextColumn("target_term", required=True),
                "notes": st.column_config.TextColumn("notes"),
            },
            key="ed_glossary_table",
        )
        if st.button("Save Glossary & Check Segments", type="primary", key="ed_save_gloss_btn"):
            clean_g = normalize_glossary_rows(edited_rows)
            st.session_state["editorial_glossary"] = clean_g
            failed_cnt = 0
            for seg in segments:
                errs = verify_glossary_on_segment(seg, clean_g)
                if errs:
                    failed_cnt += 1
            if failed_cnt:
                st.error(f"Found {failed_cnt} failed segment(s). Fix them in Editor.")
            else:
                st.success(f"Saved {len(clean_g)} locked term(s). All segments pass.")
            st.rerun()

    # =========================================================================
    # SUB-TAB 3: HUMAN REVIEW (Editor Name, Edit %, Read-Aloud Gate, Notes)
    # =========================================================================
    with t_review:
        st.caption("Edit this chapter. Read it aloud. Mark chapter as reviewed.")
        ed_name_in = st.text_input("Editor Name", value=editor_name, key="ed_editor_name_in")
        st.session_state["editorial_editor_name"] = ed_name_in

        metrics = compute_review_metrics(segments, chapter_reviews, ed_name_in)
        r1, r2, r3 = st.columns(3)
        r1.metric("Edit Percentage", f"{metrics['edit_percentage']}%")
        r2.metric("Edited Segments", f"{metrics['edited_segments']} / {metrics['total_segments']}")
        r3.metric("Chapters Read Aloud", f"{metrics['chapters_read_aloud']} / {len(metrics['chapters'])}")

        for ch in metrics["chapters"]:
            rev = chapter_reviews.setdefault(ch, {"read_aloud": False, "notes": ""})
            with st.container(border=True):
                st.markdown(f"**Chapter {ch}**")
                rev["read_aloud"] = st.checkbox(
                    "I read this chapter aloud.",
                    value=bool(rev.get("read_aloud")),
                    key=f"ed_read_aloud_{ch}",
                )
                rev["notes"] = st.text_area(
                    "Chapter Notes (idiom changed, joke changed, cultural reference changed)",
                    value=str(rev.get("notes") or ""),
                    key=f"ed_ch_notes_{ch}",
                    height=80,
                )

    # =========================================================================
    # SUB-TAB 4: QUALITY (Variation Check + Pre-Export QA Report)
    # =========================================================================
    with t_quality:
        if not segments:
            st.info("Upload a book to run quality checks.")
        else:
            rhythm = analyze_chapter_rhythm(segments)
            st.markdown("##### Chapter Sentence Rhythm")
            if rhythm["uniform_rhythm_warning"]:
                st.warning(rhythm["warning_message"])
            if rhythm["chapters"]:
                st.dataframe(rhythm["chapters"], use_container_width=True, hide_index=True)

            st.markdown("##### Pre-Export QA Report")
            qa = run_pre_export_qa(segments, glossary)
            q1, q2, q3, q4 = st.columns(4)
            q1.metric("QA Score", f"{qa['qa_score']} / 100")
            q2.metric("Critical", qa["counts_by_severity"]["Critical"])
            q3.metric("Major", qa["counts_by_severity"]["Major"])
            q4.metric("Minor", qa["counts_by_severity"]["Minor"])

            st.caption(
                f"Accuracy: {qa['counts_by_category']['Accuracy']} · "
                f"Terminology: {qa['counts_by_category']['Terminology']} · "
                f"Fluency: {qa['counts_by_category']['Fluency']} · "
                f"Style: {qa['counts_by_category']['Style']}"
            )
            if qa["issues"]:
                st.dataframe(qa["issues"], use_container_width=True, hide_index=True)
            else:
                st.success("All QA checks pass.")

    # =========================================================================
    # SUB-TAB 5: EXPORT (Transparency Card + EPUB 3, Bilingual EPUB, PDF, DOCX)
    # =========================================================================
    with t_export:
        metrics = compute_review_metrics(segments, chapter_reviews, st.session_state["editorial_editor_name"])
        qa = run_pre_export_qa(segments, glossary) if segments else {"qa_score": 0, "has_critical": False}
        rts_sum = get_runtime_secrets_service().get_active_ai_subsystem_summary()
        engine_label = st.session_state.get("editorial_last_engine") or rts_sum.get("active_provider") or "KLINGUA AI"
        card = build_transparency_card(
            engine_used=str(engine_label),
            editor_name=st.session_state["editorial_editor_name"],
            edit_percentage=metrics["edit_percentage"],
            qa_score=qa["qa_score"],
        )

        with st.container(border=True):
            st.markdown(f"#### {card['statement']}")
            tc1, tc2, tc3, tc4, tc5 = st.columns(5)
            tc1.metric("Engine", card["engine_used"])
            tc2.metric("Editor", card["editor_name"])
            tc3.metric("Edit %", f"{card['edit_percentage']}%")
            tc4.metric("QA Score", f"{card['qa_score']}/100")
            tc5.metric("Date", card["date"])

            if st.button("Send to Human Editor", key="ed_send_human_btn"):
                st.info("Open tab '3. Human Review'. Edit each chapter and check 'I read this chapter aloud.'")

        if not metrics["can_export"]:
            st.warning("Export is blocked. Complete all review steps first.")
            for reason in metrics["block_reasons"]:
                st.write(f"- {reason}")
        else:
            ordered = export_ordered_segments(segments)
            book_title = st.session_state["editorial_book_title"]
            orig_css = st.session_state["editorial_original_css"]

            e1, e2, e3, e4 = st.columns(4)
            with e1:
                epub_bytes = build_epub3_bytes(
                    ordered,
                    title=book_title,
                    author=card["editor_name"],
                    bilingual=False,
                    original_css=orig_css,
                    transparency_card=card,
                )
                val_ep = validate_epub_bytes(epub_bytes)
                if val_ep["valid"]:
                    st.download_button(
                        "Export EPUB 3",
                        data=epub_bytes,
                        file_name=f"{book_title}.epub",
                        mime="application/epub+zip",
                        type="primary",
                        use_container_width=True,
                        key="ed_dl_epub3",
                    )
                else:
                    st.error("EPUB check failed: " + "; ".join(val_ep["errors"]))
            with e2:
                bi_bytes = build_epub3_bytes(
                    ordered,
                    title=f"{book_title} (Bilingual)",
                    author=card["editor_name"],
                    bilingual=True,
                    original_css=orig_css,
                    transparency_card=card,
                )
                val_bi = validate_epub_bytes(bi_bytes)
                if val_bi["valid"]:
                    st.download_button(
                        "Export Bilingual EPUB",
                        data=bi_bytes,
                        file_name=f"{book_title}_bilingual.epub",
                        mime="application/epub+zip",
                        use_container_width=True,
                        key="ed_dl_bi_epub",
                    )
            with e3:
                pages_payload = [
                    {
                        "page_number": idx + 1,
                        "translated_text": s.get("target") or s.get("source") or "",
                        "original_text": s.get("source") or "",
                    }
                    for idx, s in enumerate(ordered)
                ]
                pdf_art = render_structured_document(
                    pages_payload,
                    output_format="pdf",
                    doc_stem=book_title,
                    target_lang=default_target_lang,
                )
                st.download_button(
                    "Export PDF",
                    data=pdf_art["bytes"],
                    file_name=pdf_art["filename"],
                    mime=pdf_art["mime"],
                    use_container_width=True,
                    key="ed_dl_pdf",
                )
            with e4:
                docx_art = render_structured_document(
                    pages_payload,
                    output_format="docx",
                    doc_stem=book_title,
                    target_lang=default_target_lang,
                )
                st.download_button(
                    "Export DOCX",
                    data=docx_art["bytes"],
                    file_name=docx_art["filename"],
                    mime=docx_art["mime"],
                    use_container_width=True,
                    key="ed_dl_docx",
                )
