"""
services/editorial_studio_ui.py
-------------------------------
ASD-STE100 Guided 5-Stage Streamlit UI for the KLINGUA AI Editorial Book Studio.

All UI text follows ASD-STE100 rules:
  - Simple sentences (max 20 words).
  - Active voice.
  - Present tense.
  - One instruction per sentence.

Guided 5-Stage Flow with Automatic Hand-Off:
  1. Editor       -> Load/auto-load book, set Voice/Genre/Style, translate 1 segment at a time.
  2. Glossary     -> Lock terms 1-to-1 and highlight failed segments in red.
  3. Human Review -> Enter Editor Name, edit segments, check "I read this chapter aloud."
  4. Quality      -> Check chapter sentence rhythm and Pre-Export QA issues.
  5. Export       -> View Transparency Card and download EPUB 3, Bilingual EPUB, PDF, DOCX.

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
    load_editorial_draft_snapshot,
    normalize_glossary_rows,
    run_pre_export_qa,
    save_editorial_draft_snapshot,
    segment_chapters_to_records,
    translate_single_segment,
    verify_glossary_on_segment,
)
from services.originality_audit import run_naturalness_and_originality_audit
from services.runtime_secrets import get_runtime_secrets_service
from services.thread_manager import sanitize_error_message

_STAGES = [
    ("editor", "1. Editor"),
    ("glossary", "2. Glossary"),
    ("review", "3. Human Review"),
    ("quality", "4. Quality"),
    ("export", "5. Export"),
]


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


def _go_to_stage(stage_key: str) -> None:
    st.session_state["ed_active_stage"] = stage_key
    st.rerun()


def render_editorial_book_studio(
    *,
    current_user: Any,
    active_bundle: Optional[Dict[str, Any]] = None,
    default_target_lang: str = "hin",
    storage_manager: Optional[Any] = None,
    auth_db: Optional[Any] = None,
    session_token: str = "",
) -> None:
    """Renders the KLINGUA AI Guided 5-Stage Editorial Book Studio using ASD-STE100 UI text."""
    st.subheader("✍️ Editorial Book Studio")
    st.caption(
        "Follow the 5 stages below in order. Use **📝 Page Editing Studio** for quick page layout fixes, "
        "or switch above to **⚡ Quick AI Correction & Offline Book RAG** for single-page diffs."
    )

    # Tenant-isolated refresh-safe draft path & persistent SQLite RAG glossary handle
    _draft_path: Optional[Path] = None
    _rag_engine: Optional[Any] = None
    _tenant_ctx: Optional[Any] = None
    if storage_manager is not None and auth_db is not None and session_token:
        try:
            from services.offline_rag_engine import OfflineBookRAG
            from services.storage_manager import resolve_within
            from services.tenant_context import tenant_job_scope

            _tenant_ctx = auth_db.mint_verified_context_for_session(session_token)
            with tenant_job_scope(_tenant_ctx):
                _t_root = storage_manager.get_tenant_root(_tenant_ctx)
                _draft_path = resolve_within(_t_root, "editorial_drafts", "latest_editorial_draft.json")
                _rag_db_p = resolve_within(_t_root, "rag", "knowledge_index.db")
            _rag_engine = OfflineBookRAG(_rag_db_p)
        except Exception:
            _draft_path = None
            _rag_engine = None

    def _persist_draft() -> None:
        if _draft_path is None:
            return
        try:
            save_editorial_draft_snapshot(
                _draft_path,
                book_title=st.session_state.get("editorial_book_title", "KLINGUA AI Book"),
                segments=st.session_state.get("segments", []),
                chapter_reviews=st.session_state.get("editorial_chapter_reviews", {}),
                chapter_styles=st.session_state.get("editorial_chapter_styles", {}),
                author_voice=st.session_state.get("editorial_author_voice", ""),
                genre=st.session_state.get("editorial_genre", "Fiction"),
                editor_name=st.session_state.get("editorial_editor_name", ""),
                original_css=st.session_state.get("editorial_original_css", ""),
            )
        except Exception:
            pass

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
    st.session_state.setdefault("ed_active_stage", "editor")
    st.session_state.setdefault("ed_autoloaded_job_id", "")

    # Auto-restore refresh-safe Editorial draft from disk if session_state is empty
    if not st.session_state["segments"] and _draft_path is not None:
        _snap = load_editorial_draft_snapshot(_draft_path)
        if _snap and _snap.get("segments"):
            st.session_state["segments"] = _snap["segments"]
            st.session_state["editorial_book_title"] = _snap.get("book_title", "KLINGUA AI Book")
            st.session_state["editorial_chapter_reviews"] = _snap.get("chapter_reviews", {})
            st.session_state["editorial_chapter_styles"] = _snap.get("chapter_styles", {})
            if _snap.get("author_voice"):
                st.session_state["editorial_author_voice"] = _snap["author_voice"]
            if _snap.get("genre") in GENRE_TEMPERATURES:
                st.session_state["editorial_genre"] = _snap["genre"]
            if _snap.get("editor_name"):
                st.session_state["editorial_editor_name"] = _snap["editor_name"]
            st.session_state["editorial_original_css"] = _snap.get("original_css", "")

    # Auto-hydrate persistent RAG glossary into Editorial Studio on first open
    if not st.session_state["editorial_glossary"] and _rag_engine is not None:
        try:
            _tid = str(getattr(current_user, "tenant_id", "") or "")
            if _tid:
                _persisted_g = _rag_engine.list_glossary(_tid, limit=100)
                if _persisted_g:
                    st.session_state["editorial_glossary"] = normalize_glossary_rows(_persisted_g)
        except Exception:
            pass

    # ---- Auto-Load Active Translation (So Editorial Studio Is Never Empty After Convert) ----
    if isinstance(active_bundle, dict) and active_bundle.get("pages"):
        b_jid = str(active_bundle.get("job_id") or active_bundle.get("book_context") or "active")
        if not st.session_state["segments"] and st.session_state.get("ed_autoloaded_job_id") != b_jid:
            chs = build_chapters_from_bundle(active_bundle)
            if chs:
                st.session_state["segments"] = segment_chapters_to_records(chs)
                st.session_state["editorial_book_title"] = str(
                    active_bundle.get("book_context") or active_bundle.get("original_filename") or "KLINGUA AI Book"
                )
                st.session_state["editorial_chapter_reviews"] = {}
                st.session_state["ed_autoloaded_job_id"] = b_jid
                st.session_state["ed_status_notice"] = (
                    "success",
                    f"Loaded '{st.session_state['editorial_book_title']}' ({len(st.session_state['segments'])} segments) from Translate & Convert.",
                )

    # Display one-shot status notice (translation results, errors, hand-off confirmations)
    notice = st.session_state.pop("ed_status_notice", None)
    if notice:
        lvl, msg = notice
        getattr(st, lvl if lvl in ("success", "warning", "error", "info") else "info")(msg)

    segments: List[Dict[str, Any]] = st.session_state["segments"]
    glossary: List[Dict[str, str]] = st.session_state["editorial_glossary"]
    chapter_reviews: Dict[int, Dict[str, Any]] = st.session_state["editorial_chapter_reviews"]
    chapter_styles: Dict[int, str] = st.session_state["editorial_chapter_styles"]
    editor_name: str = st.session_state["editorial_editor_name"]

    metrics = compute_review_metrics(segments, chapter_reviews, editor_name)
    qa_live = run_pre_export_qa(segments, glossary) if segments else {"qa_score": 0, "has_critical": False, "counts_by_severity": {"Critical": 0, "Major": 0, "Minor": 0}}
    translated_cnt = sum(1 for s in segments if str(s.get("target") or "").strip())
    rts_sum = get_runtime_secrets_service().get_active_ai_subsystem_summary()

    # ---- Guided 5-Stage Progress Rail + Next Best Action Banner ----
    stage_dots = {
        "editor": "🟢" if (segments and translated_cnt == len(segments) and metrics["failed_segments"] == 0) else ("🔴" if metrics["failed_segments"] > 0 else ("🔵" if segments else "⚪")),
        "glossary": "🔴" if metrics["failed_segments"] > 0 else ("🟢" if glossary else "⚪"),
        "review": "🟢" if metrics["all_chapters_read_aloud"] and bool(editor_name.strip()) else ("🔵" if translated_cnt > 0 else "⚪"),
        "quality": "🟢" if (segments and not qa_live["has_critical"]) else ("🔴" if qa_live["has_critical"] else "⚪"),
        "export": "🟢" if metrics["can_export"] else "⚪",
    }

    if not segments:
        next_msg = "Upload a book below. Or convert a book in Translate & Convert first."
        next_stage, next_btn_lbl = "editor", ""
    elif translated_cnt < len(segments):
        next_msg = f"Translate remaining segments ({translated_cnt} / {len(segments)} done). Click Translate in Editor."
        next_stage, next_btn_lbl = "editor", "Go to 1. Editor"
    elif metrics["failed_segments"] > 0:
        next_msg = f"Fix {metrics['failed_segments']} failed glossary segment(s) shown in red."
        next_stage, next_btn_lbl = "editor", "Fix Failed Segments"
    elif not metrics["all_chapters_read_aloud"] or not editor_name.strip():
        next_msg = "Enter Editor Name and check 'I read this chapter aloud.' for every chapter."
        next_stage, next_btn_lbl = "review", "➡️ Go to 3. Human Review"
    elif qa_live["has_critical"]:
        next_msg = f"Fix {qa_live['counts_by_severity']['Critical']} Critical QA error(s) before export."
        next_stage, next_btn_lbl = "quality", "➡️ Go to 4. Quality"
    else:
        next_msg = "All checks pass. Export EPUB 3, Bilingual EPUB, PDF, or DOCX now."
        next_stage, next_btn_lbl = "export", "➡️ Go to 5. Export"

    with st.container(border=True):
        rail_cols = st.columns(5)
        for idx_s, (sk, slbl) in enumerate(_STAGES):
            is_cur = st.session_state["ed_active_stage"] == sk
            with rail_cols[idx_s]:
                if st.button(
                    f"{stage_dots[sk]} {slbl}",
                    type="primary" if is_cur else "secondary",
                    use_container_width=True,
                    key=f"ed_rail_{sk}",
                ):
                    _go_to_stage(sk)

        na1, na2 = st.columns([3.4, 1.4])
        with na1:
            st.markdown(
                f"**Next Action:** {next_msg}  \n"
                f"Active AI Engine: **{rts_sum['status_label']}** · "
                f"Segments: `{translated_cnt}/{len(segments)}` translated · "
                f"Edited: `{metrics['edit_percentage']}%` · "
                f"QA: `{qa_live['qa_score']}/100`"
            )
        with na2:
            if next_btn_lbl and st.session_state["ed_active_stage"] != next_stage:
                if st.button(next_btn_lbl, type="primary", use_container_width=True, key="ed_next_best_btn"):
                    _go_to_stage(next_stage)

    active_stage = st.session_state["ed_active_stage"]

    # =========================================================================
    # STAGE 1: EDITOR (Load Book, Voice/Genre/Style, Translate & Side-by-Side)
    # =========================================================================
    if active_stage == "editor":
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
                        st.session_state["ed_status_notice"] = ("success", f"Loaded {len(st.session_state['segments'])} segment(s) from '{up_book.name}'.")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Load failed: {sanitize_error_message(exc)}")
                elif active_bundle and st.button("Reload Current Translation", use_container_width=True, key="ed_load_bundle_btn"):
                    chs = build_chapters_from_bundle(active_bundle)
                    st.session_state["segments"] = segment_chapters_to_records(chs)
                    st.session_state["editorial_book_title"] = str(active_bundle.get("book_context") or "KLINGUA AI Book")
                    st.session_state["editorial_chapter_reviews"] = {}
                    st.session_state["ed_status_notice"] = ("success", f"Reloaded {len(st.session_state['segments'])} segment(s).")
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

        if not segments:
            st.info("Upload a book above. Or run a book in Translate & Convert first.")
            return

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
                prog = st.progress(0.0, text=f"Translating Chapter {sel_ch} (0 / {len(ch_indices)})...")
                last_eng = ""
                ok_cnt = 0
                fail_cnt = 0
                last_err = ""
                for pos, seg_i in enumerate(ch_indices, start=1):
                    prog.progress((pos - 0.5) / max(1, len(ch_indices)), text=f"Translating {segments[seg_i]['id']} ({pos} / {len(ch_indices)})...")
                    res = translate_single_segment(
                        segments[seg_i],
                        target_lang=target_lang,
                        author_voice=author_voice,
                        genre=genre,
                        chapter_style=chosen_style,
                        glossary=glossary,
                    )
                    segments[seg_i] = res["segment"]
                    if res["error"]:
                        last_err = res["error"]
                    else:
                        ok_cnt += 1
                    if res["segment"].get("status") == "failed":
                        fail_cnt += 1
                    if res["engine_used"]:
                        last_eng = res["engine_used"]
                    prog.progress(pos / max(1, len(ch_indices)), text=f"Finished {segments[seg_i]['id']} ({pos} / {len(ch_indices)})")
                if last_eng:
                    st.session_state["editorial_last_engine"] = last_eng
                if ok_cnt == 0 and last_err:
                    st.session_state["ed_status_notice"] = (
                        "error",
                        f"Translation did not run: {last_err} Configure DigitalOcean Key or start Ollama in Admin → Cloud & AI Access Keys.",
                    )
                else:
                    st.session_state["ed_status_notice"] = (
                        "warning" if fail_cnt else "success",
                        f"Translated {ok_cnt} / {len(ch_indices)} segment(s) in Chapter {sel_ch} via `{last_eng}` ({fail_cnt} glossary failure(s)).",
                    )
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
                            _persist_draft()
                            st.rerun()
                    with b_app:
                        if st.button("Approve", key=f"app_{seg['id']}", use_container_width=True):
                            segments[seg_idx] = apply_human_edit(
                                seg, new_val, editor_name=editor_name, approve=True, glossary=glossary
                            )
                            _persist_draft()
                            st.rerun()

        st.divider()
        if st.button("➡️ Next Stage: 2. Glossary", type="primary", key="ed_handoff_to_glossary"):
            _go_to_stage("glossary")

    # =========================================================================
    # STAGE 2: GLOSSARY (st.data_editor + 1-to-1 lock + red failure check)
    # =========================================================================
    elif active_stage == "glossary":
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
        g1, g2 = st.columns([1.8, 1.4])
        with g1:
            if st.button("Save Glossary & Check Segments", type="primary", use_container_width=True, key="ed_save_gloss_btn"):
                clean_g = normalize_glossary_rows(edited_rows)
                st.session_state["editorial_glossary"] = clean_g
                # Bidirectional sync to persistent SQLite OfflineBookRAG glossary
                if _rag_engine is not None and clean_g:
                    try:
                        _tid = str(getattr(current_user, "tenant_id", "") or "")
                        if _tid:
                            _rag_engine.add_glossary_entries(
                                tenant_id=_tid,
                                book_context=st.session_state.get("editorial_book_title", "global"),
                                entries=[(g["source_term"], g["target_term"]) for g in clean_g],
                                target_lang=default_target_lang,
                            )
                    except Exception:
                        pass
                failed_cnt = 0
                for seg in segments:
                    errs = verify_glossary_on_segment(seg, clean_g)
                    if errs:
                        failed_cnt += 1
                _persist_draft()
                if failed_cnt:
                    st.session_state["ed_status_notice"] = ("error", f"Found {failed_cnt} failed segment(s). Fix them in 1. Editor.")
                else:
                    st.session_state["ed_status_notice"] = ("success", f"Saved {len(clean_g)} locked term(s) to SQLite RAG Glossary. All segments pass.")
                st.rerun()
        with g2:
            if st.button("➡️ Next Stage: 3. Human Review", use_container_width=True, key="ed_handoff_to_review"):
                _go_to_stage("review")

    # =========================================================================
    # STAGE 3: HUMAN REVIEW (Editor Name, Edit %, Read-Aloud Gate, Notes)
    # =========================================================================
    elif active_stage == "review":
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

        st.divider()
        if st.button("➡️ Next Stage: 4. Quality", type="primary", key="ed_handoff_to_quality"):
            _go_to_stage("quality")

    # =========================================================================
    # STAGE 4: QUALITY (Variation Check + Pre-Export QA Report)
    # =========================================================================
    elif active_stage == "quality":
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

            st.divider()
            st.markdown("##### 📊 Naturalness, Burstiness & Originality (Plagiarism-Safety Audit)")
            st.caption("Check for stiff translation patterns, flat sentence rhythm, and repeated passages.")
            ref_txt = st.text_area(
                "Optional: Paste a reference text to check overlap %.",
                value=st.session_state.get("ed_ref_overlap_text", ""),
                height=80,
                key="ed_ref_overlap_text",
            )
            nat = run_naturalness_and_originality_audit(segments, reference_text=ref_txt)
            n1, n2, n3, n4 = st.columns(4)
            n1.metric("Naturalness", f"{nat['naturalness_score']} / 100")
            n2.metric("Burstiness", f"{nat['burstiness']['burstiness_score']} / 100", f"CV {nat['burstiness']['cv']}")
            n3.metric("Originality", f"{nat['originality']['originality_score']} / 100")
            n4.metric("Ref Overlap", f"{nat['originality']['reference_overlap_pct']}%")

            for rec_msg in nat["recommendations"]:
                st.write(f"- {rec_msg}")
            if nat["calque_hits"]:
                st.markdown("**Stiff Translation Patterns Found**")
                st.dataframe(nat["calque_hits"], use_container_width=True, hide_index=True)
            if nat["originality"]["duplicate_spans"]:
                st.markdown("**Repeated Passages Found**")
                st.dataframe(nat["originality"]["duplicate_spans"], use_container_width=True, hide_index=True)

        st.divider()
        if st.button("➡️ Next Stage: 5. Export", type="primary", key="ed_handoff_to_export"):
            _go_to_stage("export")

    # =========================================================================
    # STAGE 5: EXPORT (Transparency Card + EPUB 3, Bilingual EPUB, PDF, DOCX)
    # =========================================================================
    elif active_stage == "export":
        metrics = compute_review_metrics(segments, chapter_reviews, st.session_state["editorial_editor_name"])
        qa = run_pre_export_qa(segments, glossary) if segments else {"qa_score": 0, "has_critical": False}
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
                _go_to_stage("review")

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

            # Save finished human-reviewed book directly to Book Library (+ DO Spaces if enabled)
            if _tenant_ctx is not None and storage_manager is not None:
                st.divider()
                if st.button("💾 Save Finished Book to 📚 Book Library (EPUB 3 + PDF)", type="primary", use_container_width=True, key="ed_save_to_book_lib_btn"):
                    try:
                        from services.local_document_loader import save_editor_bundle_to_book_folder
                        from services.storage_manager import atomic_write_bytes, resolve_within, sanitize_stem
                        from services.tenant_context import tenant_job_scope

                        clean_bk = sanitize_stem(book_title or "klingua_book")
                        with tenant_job_scope(_tenant_ctx):
                            bdir = resolve_within(storage_manager.get_tenant_root(_tenant_ctx), "books", clean_bk)
                            bdir.mkdir(parents=True, exist_ok=True)
                            ep_path = resolve_within(bdir, f"{clean_bk}.epub")
                            atomic_write_bytes(ep_path, epub_bytes)
                        ed_bundle = {
                            "doc_stem": clean_bk,
                            "book_context": clean_bk,
                            "target_lang": default_target_lang,
                            "pages": pages_payload,
                        }
                        sv_pdf = save_editor_bundle_to_book_folder(
                            ed_bundle,
                            book_context=clean_bk,
                            export_format="pdf",
                            ctx=_tenant_ctx,
                            storage_manager=storage_manager,
                            replace_latest=True,
                        )
                        sp_note = " · Synced to DigitalOcean Spaces ☁️" if sv_pdf.get("spaces_synced") else ""
                        st.success(f"Saved `{clean_bk}.epub` and `{sv_pdf['filename']}` into **📚 Book Library**{sp_note}.")
                    except Exception as sv_exc:
                        st.error(f"Could not save to Book Library: {sanitize_error_message(sv_exc)}")
