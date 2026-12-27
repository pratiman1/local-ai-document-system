"""
services/editorial_studio_ui.py
-------------------------------
Decision-Centric, Deterministic 6-Stage Streamlit UI for KLINGUA AI Editorial Book Studio
powered by DigitalOcean Serverless Inference (with safe Local Ollama / Offline fallback).

Guided 6-Stage Deterministic Pipeline:
  1. Book & DO AI Setup   -> Auto-load active book or upload, pick DigitalOcean AI model, Voice & Genre.
  2. DO AI Correction     -> Segment-by-segment or batch DigitalOcean AI literary polish with Before/After diffs.
  3. Glossary & RAG       -> Lock terms 1-to-1 (synced with SQLite OfflineBookRAG) + 1-click drift repair.
  4. Review & Improve     -> Ranked "Chances to Improve" + 1-click DO AI auto-improve + Human read-aloud sign-off.
  5. System Benchmark     -> Compare Input vs Output against System Benchmarks (>= 85/100) + DO AI Critic.
  6. Viewer & Publish     -> Inline Universal Output Viewer (PDF, EPUB 3, Bilingual EPUB, DOCX, HTML5, XLSX)
                             + Transparency Card + 1-click Publish to Book Library.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import hashlib
import html as html_lib
import io
import time
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import streamlit as st

from exporters.book_navigation import language_tag
from exporters.edition_details import add_edition_to_epub
from exporters.epub3_exporter import build_epub3_bytes, validate_epub_bytes
from exporters.format_writers import render_structured_document
from exporters.universal_exact_exporter import standard_heading
from services.book_quality_benchmark import run_book_deliverable_benchmark
from services.edition_store import Edition, EditionStore
from services.editorial_studio import (
    CHAPTER_STYLES,
    EDITORIAL_BENCHMARK_TARGETS,
    GENRE_TEMPERATURES,
    analyze_chapter_rhythm,
    apply_human_edit,
    build_transparency_card,
    compute_editorial_pipeline_state,
    compute_review_metrics,
    export_ordered_segments,
    find_improvement_opportunities,
    get_genre_temperature,
    improve_flagged_segments_with_ai,
    improve_segment_with_do_ai,
    load_editorial_draft_snapshot,
    normalize_glossary_rows,
    open_bundle_in_studio,
    run_pre_export_qa,
    save_editorial_draft_snapshot,
    segment_chapters_to_records,
    studio_book,
    segments_to_benchmark_bundle,
    translate_single_segment,
    verify_glossary_on_segment,
)
from services.correction_terms import MACHINE_TARGET, TermSuggestion, dismiss, replace_elsewhere, suggest_terms
from services.originality_audit import run_naturalness_and_originality_audit
from services.output_viewer import extract_structured_preview
from services.runtime_secrets import get_runtime_secrets_service
from services.terminology_store import get_terminology_store
from services.thread_manager import sanitize_error_message

_STAGE_ICON = {
    "done": "✅",
    "active": "🔵",
    "attention": "⚠️",
    "locked": "⚪",
}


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


def render_do_ai_command_bar(
    key_prefix: str = "ed_do",
    *,
    current_user: Optional[Any] = None,
    estimated_chars: int = 2400,
    book_title: str = "",
) -> Dict[str, Any]:
    """
    Shared DigitalOcean Serverless Inference Command Bar with:
      - Live model discovery & selector
      - Live user monthly AI budget & spend meter (strictly Admin RBAC enforced)
      - Pre-execution cost estimate (USD & INR) + explicit User Cost Consent checkbox
    Returns `{active_provider, selected_model, do_configured, status_label, can_run_do_ai, cost_consent_accepted, budget_check}`.
    """
    from services.ai_usage_ledger import (
        estimate_ai_call_cost,
        format_usd,
        get_ai_usage_ledger,
        get_current_ai_actor,
    )

    rts = get_runtime_secrets_service()
    rts_sum = rts.get_active_ai_subsystem_summary()
    do_cfg = rts.get_do_inference_config()
    do_models = list(st.session_state.get("_ed_live_do_models") or [])
    if not do_models:
        do_models = rts.get_available_do_models()
    # If DO key is configured but /v1/models wasn't cached yet, fetch live models once per session
    if do_cfg.get("configured") and not do_cfg.get("available_models") and not st.session_state.get("_ed_live_do_models_fetched"):
        st.session_state["_ed_live_do_models_fetched"] = True
        live_m = rts.fetch_live_do_models(timeout=6.0)
        if live_m:
            st.session_state["_ed_live_do_models"] = live_m
            do_models = live_m

    if not do_models:
        do_models = [do_cfg.get("polish_model") or "llama3.3-70b-instruct"]

    actor = current_user if current_user is not None else get_current_ai_actor()
    uname = str(getattr(actor, "username", "") or "user").strip()
    urole = str(getattr(actor, "role", "user") or "user").strip().lower()
    ledger = get_ai_usage_ledger()

    with st.container(border=True):
        c1, c2, c3 = st.columns([2.1, 1.9, 1.2])
        with c1:
            if do_cfg.get("configured"):
                st.markdown("**Editorial AI Engine:** ☁️ DigitalOcean Serverless Inference (Ready)")
                _prio = list(rts_sum.get("priority") or [])
                _prio_note = (
                    " · *(Explicitly targets DO AI here even when global priority prefers local/human)*"
                    if _prio and _prio[0] != "do_inference"
                    else ""
                )
                st.caption(f"Endpoint: `{do_cfg.get('base_url')}`{_prio_note}")
            else:
                st.markdown(f"**Editorial AI Engine:** {rts_sum['status_label']}")
                st.caption(
                    "🔑 DigitalOcean Serverless Inference key not configured — add it in "
                    "**🛡️ Admin Governance → Cloud & AI Access Keys** to enable cloud editorial runs."
                )
        with c2:
            chosen_model = st.selectbox(
                "DigitalOcean AI Model",
                options=do_models,
                key=f"{key_prefix}_model_select",
                help="Models auto-fetched from your DigitalOcean Serverless Inference `/v1/models` endpoint.",
            )
            st.session_state["editorial_do_model"] = chosen_model

        # Compute pre-execution cost estimate + live user budget & RBAC check
        est = estimate_ai_call_cost(
            model=chosen_model,
            provider="do_inference" if do_cfg.get("configured") else rts_sum["active_provider"],
            input_chars=max(400, int(estimated_chars)),
        )
        bchk = ledger.check_user_budget_and_policy(
            username=uname,
            role=urole,
            estimated_cost_usd=est["estimated_cost_usd"],
            provider="do_inference" if do_cfg.get("configured") else "ollama",
        )

        # Show User Budget Meter & Pre-Execution Cost Consent Gate
        consent_accepted = True
        if do_cfg.get("configured"):
            bm1, bm2 = st.columns([2.1, 2.5])
            with bm1:
                st.caption(
                    f"💰 **Your Monthly DO AI Budget (`{uname}`):** "
                    f"Used **{format_usd(bchk['user_month_spend_usd'])}** / **{format_usd(bchk['user_monthly_budget_usd'])}** "
                    f"(Remaining: **{format_usd(bchk['remaining_usd'])}** · Today: **{format_usd(bchk['user_today_spend_usd'])}**)"
                )
                st.progress(min(1.0, float(bchk["pct_used"]) / 100.0))
            with bm2:
                if not bchk["allowed"]:
                    st.error(f"🔒 **Admin Control Active:** {bchk['reason']}")
                    consent_accepted = False
                else:
                    st.caption(
                        f"📊 **Estimated Run Cost (`{chosen_model}`):** "
                        f"`~{est['estimated_total_tokens']:,} tokens` · "
                        f"**{format_usd(est['estimated_cost_usd'])} USD** (≈ ₹{est['estimated_cost_inr']:.2f}) · "
                        f"Rate: `${est['unit_in_per_1m_usd']:.2f} / 1M tokens`"
                    )
                    if bchk["require_cost_consent"]:
                        consent_accepted = st.checkbox(
                            f"I understand and accept the DigitalOcean AI usage cost ({format_usd(est['estimated_cost_usd'])} est. · logged to my monthly budget).",
                            value=bool(st.session_state.get("do_ai_cost_consent_accepted", False)),
                            key=f"{key_prefix}_cost_consent_chk",
                        )
                        st.session_state["do_ai_cost_consent_accepted"] = consent_accepted
                        if not consent_accepted:
                            st.warning("⚠️ Check the cost acceptance box above to unlock DigitalOcean AI actions.")

        can_run_do_ai = bool(bchk["allowed"] and (consent_accepted or not do_cfg.get("configured")))

        with c3:
            st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
            if st.button(
                "⚡ Verify DO AI",
                width="stretch",
                disabled=not can_run_do_ai,
                key=f"{key_prefix}_verify_btn",
            ):
                from services.local_ai_formatter import build_word_diff_html

                sample_src = "In 1947, India began a new chapter of hope and courage."
                sample_draft = "1947 में भारत ने आशा और साहस का नया chapter शुरू किया गया था।"
                t0 = time.monotonic()
                vres = rts.call_active_ai_polisher(
                    system_prompt=(
                        "You are a senior Hindi literary editor. Rewrite the draft into natural, "
                        "human-translated Hindi prose preserving '1947'. Return ONLY the improved Hindi sentence."
                    ),
                    user_prompt=f"Source: {sample_src}\nDraft: {sample_draft}",
                    purpose="polish",
                    preferred_model=chosen_model,
                    prefer_do_inference=True,
                    actor=actor,
                    action_label="Verify DO AI",
                    book_title=book_title or "Quick Verify",
                    consent_accepted=consent_accepted,
                )
                elapsed = round(time.monotonic() - t0, 2)
                st.session_state[f"{key_prefix}_verify_res"] = {
                    "res": vres,
                    "elapsed": elapsed,
                    "diff_html": build_word_diff_html(sample_draft, str(vres.get("text") or sample_draft)),
                }

        vpack = st.session_state.get(f"{key_prefix}_verify_res")
        if isinstance(vpack, dict):
            vr = vpack["res"]
            if not vr.get("used_fallback") and vr.get("text"):
                tok_n = int(vr.get("input_tokens", 0)) + int(vr.get("output_tokens", 0))
                cost_s = format_usd(float(vr.get("cost_usd", 0.0)))
                st.success(
                    f"🟢 Verified **{vr.get('provider')}** (`{vr.get('model')}`) in **`{vpack['elapsed']}s`** "
                    f"· Logged: **`{tok_n} tokens` · `{cost_s}`**"
                )
                st.markdown(vpack["diff_html"], unsafe_allow_html=True)
            else:
                st.warning(
                    f"⚠️ Fallback triggered (`{vpack['elapsed']}s`): {vr.get('fallback_reason') or 'Provider unavailable.'}"
                )

    return {
        "active_provider": rts_sum["active_provider"],
        "selected_model": chosen_model,
        "do_configured": bool(do_cfg.get("configured")),
        "status_label": rts_sum["status_label"],
        "can_run_do_ai": can_run_do_ai,
        "cost_consent_accepted": consent_accepted,
        "budget_check": bchk,
    }


def _keep_typed_corrections(segments: List[Dict[str, Any]], glossary: List[Dict[str, str]], editor: str) -> bool:
    """
    Moves what the editor typed into the segments, before any button of this run is handled. `shown` is the text
    each box was filled with: a box that no longer fits its segment, for example after an AI polish, is refilled.
    """
    shown = st.session_state.get("ed_shown_texts")
    if not isinstance(shown, dict) or shown.get("segments") is not segments:
        shown = st.session_state["ed_shown_texts"] = {"segments": segments, "texts": {}}
    texts: Dict[str, str] = shown["texts"]
    changed = False
    for seg in segments:
        sid, target = seg["id"], str(seg.get("target") or "")
        if sid in st.session_state and texts.get(sid) == target and st.session_state[sid] != target:
            seg.update(apply_human_edit(seg, st.session_state[sid], editor_name=editor, glossary=glossary))
            changed = True
        elif sid in st.session_state and texts.get(sid) != target:
            st.session_state[sid] = target
        texts[sid] = str(seg.get("target") or "")
    return changed


def _render_term_suggestions(
    suggestions: List[TermSuggestion],
    segments: List[Dict[str, Any]],
    *,
    accept: Callable[[str, str], None],
    persist: Callable[[], None],
) -> None:
    """Asks for each correction whether it holds for the whole book."""
    for sug in suggestions:
        key = hashlib.sha1(f"{sug.segment_id}|{sug.old}|{sug.new}".encode()).hexdigest()[:10]
        with st.container(border=True):
            st.markdown(f"📖 You changed **{sug.old}** to **{sug.new}**. Use it in the whole book?")
            left, right = st.columns([1.6, 1.4])
            source = left.selectbox("Source term", options=list(sug.sources), accept_new_options=True, key=f"ed_term_src_{key}")
            spread = bool(sug.elsewhere) and right.checkbox(
                f"Also change the paragraphs that still say it ({len(sug.elsewhere)})",
                value=True,
                key=f"ed_term_all_{key}",
                help="Approved paragraphs stay as they are. Changed ones wait for your approval.",
            )
            yes, no = st.columns(2)
            if yes.button("Add to glossary", type="primary", width="stretch", key=f"ed_term_yes_{key}", disabled=not source):
                n = len(replace_elsewhere(segments, source, sug.old, sug.new)) if spread else 0
                accept(source, sug.new)
                dismiss(segments, sug)
                persist()
                st.toast(f"{source} → {sug.new} is in the glossary. {n} other paragraph(s) changed.")
                st.rerun()
            if no.button("Only here", width="stretch", key=f"ed_term_no_{key}"):
                dismiss(segments, sug)
                persist()
                st.rerun()


def _render_editions(terms: Any, place: Dict[str, str]) -> None:
    """Shows which other editions share their terms with this book, and lets a person change that."""
    tenant, book = place["tenant_id"], place["book_context"]
    editions = terms.other_editions(tenant_id=tenant, book_context=book)
    if editions:
        inherited = len(terms.inherited_terms(**place))
        left, right = st.columns([3, 1.2])
        left.caption(f"Shares its glossary with: {', '.join(editions)} ({inherited} term(s) taken over).")
        if right.button("Not the same book", width="stretch", key="ed_edition_unlink"):
            terms.unlink_edition(tenant_id=tenant, book_context=book)
            st.rerun()
        return
    others = [name for name in terms.books_with_terms(tenant_id=tenant) if name != book]
    if others:
        left, right = st.columns([3, 1.2], vertical_alignment="bottom")
        earlier = left.selectbox(
            "Earlier edition of this book", options=others, index=None, placeholder="None", key="ed_edition_pick"
        )
        if right.button("Use its glossary", width="stretch", key="ed_edition_link", disabled=not earlier):
            terms.link_edition(tenant_id=tenant, book_context=book, earlier_book=earlier)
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
    """Renders the Decision-Centric 6-Stage DigitalOcean AI Editorial Book Studio."""
    st.subheader("✍️ Editorial Book Studio — DigitalOcean AI Human-Grade Pipeline")

    _ed_route = str(st.session_state.get("editorial_origin_route") or "Direct Editorial Studio")
    _ed_bk_lbl = str(
        st.session_state.get("editorial_book_title")
        or (active_bundle.get("original_filename") if isinstance(active_bundle, dict) else "")
        or "No book loaded"
    )
    st.caption(f"📍 **Route:** `{_ed_route}` → **Editorial Studio** · **Book:** `{_ed_bk_lbl}`")

    if isinstance(active_bundle, dict) and active_bundle.get("pages"):
        from services.book_quality_benchmark import classify_bundle_empty_triage as _ed_empty_triage
        _ed_tr = _ed_empty_triage(active_bundle)
        if _ed_tr.get("is_catastrophic_empty"):
            st.error(
                f"🚨 **Empty / Broken Translation Bundle Detected** "
                f"(`{_ed_tr.get('output_words', 0):,}` translated words across "
                f"`{_ed_tr.get('translated_pages', 0)}/{_ed_tr.get('total_pages', 0)}` pages). "
                "Do not spend DigitalOcean AI credits polishing an empty draft — open **Page Editing Studio** "
                "or **Book Library** to permanently delete this broken job and move to your next book."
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

    # Initialize persistent session state
    st.session_state.setdefault("segments", [])
    st.session_state.setdefault("editorial_book", {})
    st.session_state.setdefault("editorial_book_title", "KLINGUA AI Book")
    st.session_state.setdefault("editorial_original_css", "")
    st.session_state.setdefault("editorial_author_voice", "Clear, natural literary human voice")
    st.session_state.setdefault("editorial_genre", "Fiction")
    st.session_state.setdefault("editorial_chapter_styles", {})
    st.session_state.setdefault("editorial_glossary", [])
    st.session_state.setdefault("editorial_chapter_reviews", {})
    st.session_state.setdefault("editorial_editor_name", getattr(current_user, "username", "") or "")
    st.session_state.setdefault("editorial_last_engine", "")
    st.session_state.setdefault("editorial_loaded_sig", "")
    st.session_state.setdefault("editorial_benchmark_report", None)
    st.session_state.setdefault("ed_active_stage", "setup")

    # Zero silent auto-loading: check if a saved draft exists so the user can explicitly choose to resume it
    _saved_draft_snap = load_editorial_draft_snapshot(_draft_path) if (_draft_path is not None and not st.session_state["segments"]) else None

    def _persist_draft() -> None:
        if _draft_path is not None and st.session_state.get("segments"):
            try:
                save_editorial_draft_snapshot(
                    _draft_path,
                    book_title=st.session_state["editorial_book_title"],
                    segments=st.session_state["segments"],
                    chapter_reviews=st.session_state["editorial_chapter_reviews"],
                    chapter_styles=st.session_state["editorial_chapter_styles"],
                    author_voice=st.session_state["editorial_author_voice"],
                    genre=st.session_state["editorial_genre"],
                    editor_name=st.session_state["editorial_editor_name"],
                    original_css=st.session_state["editorial_original_css"],
                    book=st.session_state["editorial_book"],
                )
            except Exception as exc:
                st.error(f"Your work could not be saved: {sanitize_error_message(exc)}")

    # The languages belong to the book, whatever is chosen on the translation screen by now.
    _book = st.session_state["editorial_book"] or studio_book(st.session_state["editorial_book_title"])
    default_target_lang = _book.get("target_lang") or default_target_lang
    _source_lang = _book.get("source_lang") or "eng"
    # One glossary for the Studio, the translation and the QA panel.
    _terms: Optional[Any] = None
    _term_place: Dict[str, str] = {}
    if _tenant_ctx is not None and storage_manager is not None:
        _terms = get_terminology_store(storage_manager.base_dir / "book_terminology.db")
        _term_place = {
            "tenant_id": str(_tenant_ctx.tenant_id),
            "book_context": _book["context"],
            "source_lang": _source_lang,
            "target_lang": default_target_lang,
        }
        if st.session_state["segments"]:
            st.session_state["editorial_glossary"] = normalize_glossary_rows(_terms.glossary_rows(**_term_place))

    def _save_glossary(rows: List[Dict[str, str]]) -> None:
        locked = normalize_glossary_rows(rows)
        if _terms is not None:
            _terms.save_glossary(**_term_place, rows=locked, updated_by=st.session_state["editorial_editor_name"] or "Editor")
        if _rag_engine is not None and _tenant_ctx is not None and locked:
            _rag_engine.add_glossary_entries(
                tenant_id=str(_tenant_ctx.tenant_id),
                book_context=_book["context"],
                entries=[(g["source_term"], g["target_term"]) for g in locked],
                target_lang=default_target_lang,
            )
        st.session_state["editorial_glossary"] = locked
        for seg in st.session_state["segments"]:
            was_failed = seg.get("status") == "failed"
            if not verify_glossary_on_segment(seg, locked) and was_failed:
                seg["status"] = "edited" if seg.get("edited") else "translated"
        st.session_state["editorial_benchmark_report"] = None

    def _add_term(source: str, target: str) -> None:
        others = [g for g in st.session_state["editorial_glossary"] if g["source_term"].lower() != source.strip().lower()]
        _save_glossary([{"source_term": source, "target_term": target, "notes": ""}, *others])

    def _suggestions(segments: List[Dict[str, Any]], only: str = "") -> List[TermSuggestion]:
        known = {g["source_term"]: g["target_term"] for g in st.session_state["editorial_glossary"]}
        return suggest_terms(segments, known, only=only)

    if _keep_typed_corrections(
        st.session_state["segments"],
        st.session_state["editorial_glossary"],
        st.session_state["editorial_editor_name"] or "Editor",
    ):
        st.session_state["editorial_benchmark_report"] = None
        _persist_draft()

    # User-Controlled DO AI Run Scope (controls exact pre-run cost estimate)
    _all_segs = list(st.session_state.get("segments") or [])
    _scope_opt = st.radio(
        "🎯 DigitalOcean AI Run Scope (controls estimated token cost)",
        options=["sample_5", "pending_only", "entire_book"],
        horizontal=True,
        format_func=lambda sc: {
            "sample_5": f"⚡ Quick Test (First 5 of {len(_all_segs)} segments)",
            "pending_only": "🔍 Pending / Unedited Segments Only",
            "entire_book": f"📚 Entire Loaded Book ({len(_all_segs)} segments)",
        }[sc],
        key="ed_do_run_scope",
    ) if _all_segs else "sample_5"
    if _scope_opt == "sample_5":
        _scoped_segs = _all_segs[:5]
    elif _scope_opt == "pending_only":
        _scoped_segs = [s for s in _all_segs if not s.get("locked") and not s.get("human_edited")]
    else:
        _scoped_segs = _all_segs

    # Shared DigitalOcean AI Command Bar (with live user budget & scoped pre-run cost consent)
    _est_book_chars = sum(len(str(s.get("source") or "")) + len(str(s.get("target") or "")) for s in _scoped_segs)
    do_bar = render_do_ai_command_bar(
        key_prefix="ed_studio_do",
        current_user=current_user,
        estimated_chars=max(400, _est_book_chars),
        book_title=st.session_state["editorial_book_title"],
    )
    chosen_do_model = do_bar["selected_model"]
    can_run_do_ai = bool(do_bar["can_run_do_ai"])

    segments: List[Dict[str, Any]] = st.session_state["segments"]
    glossary: List[Dict[str, str]] = st.session_state["editorial_glossary"]
    chapter_reviews: Dict[int, Dict[str, Any]] = st.session_state["editorial_chapter_reviews"]
    bm_rep: Optional[Dict[str, Any]] = st.session_state.get("editorial_benchmark_report")

    # Compute deterministic 6-stage pipeline state
    pipe_state = compute_editorial_pipeline_state(
        segments,
        glossary,
        chapter_reviews,
        st.session_state["editorial_editor_name"],
        bm_rep,
        target_lang=default_target_lang,
    )

    # Normalize active stage key
    valid_stage_keys = [s["key"] for s in pipe_state["stages"]]
    if st.session_state["ed_active_stage"] not in valid_stage_keys:
        st.session_state["ed_active_stage"] = pipe_state["recommended_stage"]
    active_stage = st.session_state["ed_active_stage"]

    # ---- Decision-Centric "Next Recommended Action" Banner ----
    with st.container(border=True):
        nb1, nb2 = st.columns([2.6, 1.6])
        with nb1:
            if segments:
                st.markdown(
                    f"**📖 Active Book:** `{st.session_state['editorial_book_title']}` ({len(segments)} segments) · "
                    f"**Target:** `{default_target_lang.upper()}` · "
                    f"**Benchmark:** `{pipe_state['benchmark_score']}/100` "
                    f"({'🏆 Certified' if pipe_state['benchmark_passed'] else 'Pending Gate'})"
                )
            else:
                st.markdown(
                    "**📖 No Book Loaded Yet** — Choose a book below (from **Book Library**, **Current Session**, "
                    "**Saved Draft**, or **Upload**) before running DigitalOcean AI."
                )
            st.info(f"**👉 Next Recommended Decision:** {pipe_state['next_action_label']}")
        with nb2:
            st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
            if segments:
                if st.button(
                    "✖️ Unload / Switch Book",
                    width="stretch",
                    key="ed_unload_book_btn",
                ):
                    st.session_state["segments"] = []
                    st.session_state["editorial_book_title"] = "KLINGUA AI Book"
                    st.session_state["editorial_loaded_sig"] = ""
                    st.session_state["editorial_book"] = {}
                    st.session_state["editorial_glossary"] = []
                    st.session_state["editorial_benchmark_report"] = None
                    st.session_state["ed_active_stage"] = "setup"
                    st.rerun()
            if st.button(
                pipe_state["next_action_button"],
                type="primary",
                width="stretch",
                key="ed_decision_next_btn",
                disabled=(not segments and pipe_state["recommended_stage"] != "setup"),
            ):
                _go_to_stage(pipe_state["recommended_stage"])

        # ---- Visual 6-Stage Deterministic Progress Rail ----
        rail_cols = st.columns(6)
        for col, stg in zip(rail_cols, pipe_state["stages"]):
            ico = _STAGE_ICON.get(stg["status"], "⚪")
            is_cur = active_stage == stg["key"]
            with col:
                if st.button(
                    f"{ico} {stg['label']}",
                    type="primary" if is_cur else "secondary",
                    width="stretch",
                    key=f"ed_rail_{stg['key']}",
                ):
                    _go_to_stage(stg["key"])
                st.caption(stg["summary"])

    st.divider()

    # =========================================================================
    # STAGE 1: BOOK & DIGITALOCEAN AI VOICE SETUP
    # =========================================================================
    if active_stage == "setup":
        st.markdown("#### 1. Book Source, Author Voice & Style Setup")
        if _saved_draft_snap and _saved_draft_snap.get("segments"):
            with st.container(border=True):
                ds1, ds2 = st.columns([2.6, 1.4])
                with ds1:
                    st.info(
                        f"💾 **Saved Editorial Draft Available:** `{_saved_draft_snap.get('book_title') or 'KLINGUA AI Book'}` "
                        f"({len(_saved_draft_snap['segments'])} segments) — click to resume at your discretion."
                    )
                with ds2:
                    if st.button("💾 Resume Saved Draft", type="primary", width="stretch", key="ed_resume_saved_draft_btn"):
                        st.session_state["segments"] = _saved_draft_snap["segments"]
                        st.session_state["editorial_book_title"] = _saved_draft_snap.get("book_title") or "KLINGUA AI Book"
                        st.session_state["editorial_chapter_reviews"] = _saved_draft_snap.get("chapter_reviews") or {}
                        st.session_state["editorial_chapter_styles"] = _saved_draft_snap.get("chapter_styles") or {}
                        st.session_state["editorial_author_voice"] = _saved_draft_snap.get("author_voice") or ""
                        st.session_state["editorial_genre"] = _saved_draft_snap.get("genre") or "Fiction"
                        if _saved_draft_snap.get("editor_name"):
                            st.session_state["editorial_editor_name"] = _saved_draft_snap["editor_name"]
                        st.session_state["editorial_original_css"] = _saved_draft_snap.get("original_css") or ""
                        st.session_state["editorial_book"] = _saved_draft_snap.get("book") or studio_book(
                            Path(st.session_state["editorial_book_title"]).stem, target_lang=default_target_lang
                        )
                        st.rerun()
        s1a, s1b = st.columns([1.4, 1.6])
        with s1a:
            with st.container(border=True):
                st.markdown("**Load Book Into Editorial Pipeline**")
                if active_bundle and active_bundle.get("pages"):
                    if st.button(
                        f"📥 Sync Current Translated Book ({len(active_bundle['pages'])} Pages)",
                        type="primary",
                        width="stretch",
                        key="ed_sync_active_btn",
                    ):
                        open_bundle_in_studio(st.session_state, active_bundle)
                        _persist_draft()
                        st.rerun()

                up_book = st.file_uploader(
                    "Or upload a book file (.pdf, .docx, .epub, .txt, .md)",
                    type=["pdf", "docx", "epub", "txt", "md"],
                    key="ed_book_uploader",
                )
                if up_book is not None and st.button("Load Uploaded File", width="stretch", key="ed_load_up_btn"):
                    try:
                        chapters, orig_css = _extract_uploaded_book_chapters(up_book)
                        st.session_state["segments"] = segment_chapters_to_records(chapters)
                        st.session_state["editorial_book_title"] = Path(up_book.name).stem
                        st.session_state["editorial_original_css"] = orig_css
                        st.session_state["editorial_book"] = studio_book(
                            Path(up_book.name).stem, target_lang=default_target_lang
                        )
                        st.session_state["editorial_chapter_reviews"] = {
                            ch["chapter"]: {"read_aloud": False, "notes": ""} for ch in chapters
                        }
                        st.session_state["editorial_benchmark_report"] = None
                        _persist_draft()
                        st.success(f"Loaded {len(st.session_state['segments'])} aligned paragraph segments.")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Could not read file: {sanitize_error_message(exc)}")

        with s1b:
            with st.container(border=True):
                st.markdown("**Human Voice & Genre Controls**")
                st.session_state["editorial_book_title"] = st.text_input(
                    "Book Title",
                    value=st.session_state["editorial_book_title"],
                    key="ed_title_in",
                )
                st.session_state["editorial_author_voice"] = st.text_input(
                    "Author Voice (guides DigitalOcean AI tone & cadence)",
                    value=st.session_state["editorial_author_voice"],
                    key="ed_voice_in",
                )
                genres = list(GENRE_TEMPERATURES.keys())
                g_idx = genres.index(st.session_state["editorial_genre"]) if st.session_state["editorial_genre"] in genres else 0
                st.session_state["editorial_genre"] = st.selectbox(
                    "Genre (auto-tunes AI temperature)",
                    options=genres,
                    index=g_idx,
                    key="ed_genre_in",
                )
                st.caption(
                    f"Active Genre Temperature: `{get_genre_temperature(st.session_state['editorial_genre'])}` · "
                    f"Model: `{chosen_do_model}`"
                )

                ch_nums = sorted({int(s.get("chapter", 1)) for s in st.session_state["segments"]}) or [1]
                sel_ch_s1 = st.selectbox("Chapter Style Override", options=ch_nums, format_func=lambda c: f"Chapter {c}", key="ed_s1_ch_sel")
                cur_sty = st.session_state["editorial_chapter_styles"].get(sel_ch_s1, CHAPTER_STYLES[0])
                st.session_state["editorial_chapter_styles"][sel_ch_s1] = st.selectbox(
                    f"Style for Chapter {sel_ch_s1}",
                    options=list(CHAPTER_STYLES),
                    index=list(CHAPTER_STYLES).index(cur_sty) if cur_sty in CHAPTER_STYLES else 0,
                    key=f"ed_s1_sty_{sel_ch_s1}",
                )

        if st.session_state["segments"]:
            st.divider()
            if st.button("➡️ Next Stage: 2. DigitalOcean AI Correction", type="primary", key="ed_s1_next"):
                _persist_draft()
                _go_to_stage("correct")

    # =========================================================================
    # STAGE 2: DIGITALOCEAN AI CORRECTION & SEGMENT EDITOR
    # =========================================================================
    elif active_stage == "correct":
        st.markdown("#### 2. DigitalOcean AI Literary Correction (Paragraph-Aligned)")
        if not segments:
            st.info("Load a book in Stage 1 first.")
            return

        ch_nums = sorted({int(s.get("chapter", 1)) for s in segments})
        top_c1, top_c2, top_c3 = st.columns([1.4, 1.6, 1.6])
        with top_c1:
            sel_ch = st.selectbox("Chapter", options=ch_nums, format_func=lambda c: f"Chapter {c}", key="ed_s2_ch")
        ch_segs = [s for s in segments if int(s.get("chapter", 1)) == sel_ch]
        with top_c2:
            st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
            if st.button(
                f"✨ Polish Chapter {sel_ch} with DO AI ({len(ch_segs)} segs)",
                type="primary",
                width="stretch",
                disabled=not can_run_do_ai,
                key=f"ed_do_polish_ch_{sel_ch}",
            ):
                pbar = st.progress(0.0, text=f"Polishing Chapter {sel_ch} with {chosen_do_model}...")
                changed_n = 0
                diffs_log: List[Dict[str, Any]] = []
                for idx_i, seg in enumerate(ch_segs, start=1):
                    pbar.progress(idx_i / max(1, len(ch_segs)), text=f"Polishing {seg['id']} ({idx_i}/{len(ch_segs)})...")
                    if not str(seg.get("target") or "").strip():
                        tr = translate_single_segment(
                            seg,
                            target_lang=default_target_lang,
                            author_voice=st.session_state["editorial_author_voice"],
                            genre=st.session_state["editorial_genre"],
                            chapter_style=st.session_state["editorial_chapter_styles"].get(sel_ch, "Narrative"),
                            glossary=glossary,
                            preferred_model=chosen_do_model,
                            prefer_do_inference=True,
                        )
                        seg.update(tr["segment"])
                        st.session_state["editorial_last_engine"] = tr["engine_used"]
                        changed_n += 1
                    else:
                        ir = improve_segment_with_do_ai(
                            seg,
                            target_lang=default_target_lang,
                            author_voice=st.session_state["editorial_author_voice"],
                            genre=st.session_state["editorial_genre"],
                            chapter_style=st.session_state["editorial_chapter_styles"].get(sel_ch, "Narrative"),
                            glossary=glossary,
                            preferred_model=chosen_do_model,
                            editor_name=st.session_state["editorial_editor_name"] or "DigitalOcean AI",
                        )
                        seg.update(ir["segment"])
                        st.session_state["editorial_last_engine"] = ir["engine_used"]
                        if ir["changed"]:
                            changed_n += 1
                            diffs_log.append({"segment_id": seg["id"], "diff_html": ir["diff_html"]})
                pbar.progress(1.0, text=f"Chapter {sel_ch} polished ({changed_n} segment(s) updated)!")
                st.session_state["editorial_benchmark_report"] = None
                st.session_state["ed_last_batch_diffs"] = diffs_log[:10]
                _persist_draft()
                st.rerun()

        with top_c3:
            st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
            if st.button(
                f"🚀 Translate / Polish Entire Book ({len(segments)} segs)",
                width="stretch",
                disabled=not can_run_do_ai,
                key="ed_do_polish_all_btn",
            ):
                pbar = st.progress(0.0, text=f"Running DigitalOcean AI across all {len(segments)} segments...")
                upd_n = 0
                for idx_i, seg in enumerate(segments, start=1):
                    pbar.progress(idx_i / max(1, len(segments)), text=f"Polishing {seg['id']} ({idx_i}/{len(segments)})...")
                    ch = int(seg.get("chapter", 1))
                    ir = improve_segment_with_do_ai(
                        seg,
                        target_lang=default_target_lang,
                        author_voice=st.session_state["editorial_author_voice"],
                        genre=st.session_state["editorial_genre"],
                        chapter_style=st.session_state["editorial_chapter_styles"].get(ch, "Narrative"),
                        glossary=glossary,
                        preferred_model=chosen_do_model,
                        editor_name=st.session_state["editorial_editor_name"] or "DigitalOcean AI",
                    )
                    seg.update(ir["segment"])
                    st.session_state["editorial_last_engine"] = ir["engine_used"]
                    if ir["changed"]:
                        upd_n += 1
                pbar.progress(1.0, text=f"Book polished ({upd_n} segment(s) improved)!")
                st.session_state["editorial_benchmark_report"] = None
                _persist_draft()
                st.rerun()

        # Show latest Before/After word diffs if available
        last_diffs = st.session_state.get("ed_last_batch_diffs") or []
        if last_diffs:
            with st.expander(f"🔍 Latest DigitalOcean AI Before/After Diffs ({len(last_diffs)} shown)", expanded=False):
                for d in last_diffs:
                    st.markdown(f"**`{d['segment_id']}`**")
                    st.markdown(d["diff_html"], unsafe_allow_html=True)

        # Side-by-side segment cards (bounded to current chapter)
        for seg in ch_segs:
            sid = seg["id"]
            is_failed = seg.get("status") == "failed"
            with st.container(border=True):
                h1, h2, h3 = st.columns([2.2, 1.0, 1.0])
                h1.markdown(f"**`{sid}`** — {_status_badge_md(seg.get('status', 'pending'))}")
                with h2:
                    if st.button("✨ Polish with DO AI", key=f"ed_one_do_{sid}", disabled=not can_run_do_ai, width="stretch"):
                        ir = improve_segment_with_do_ai(
                            seg,
                            target_lang=default_target_lang,
                            author_voice=st.session_state["editorial_author_voice"],
                            genre=st.session_state["editorial_genre"],
                            chapter_style=st.session_state["editorial_chapter_styles"].get(sel_ch, "Narrative"),
                            glossary=glossary,
                            preferred_model=chosen_do_model,
                            editor_name=st.session_state["editorial_editor_name"] or "DigitalOcean AI",
                        )
                        seg.update(ir["segment"])
                        st.session_state["editorial_last_engine"] = ir["engine_used"]
                        st.session_state["editorial_benchmark_report"] = None
                        _persist_draft()
                        st.rerun()
                with h3:
                    if st.button("✅ Approve", key=f"ed_app_{sid}", width="stretch"):
                        seg["status"] = "approved"
                        seg["editor"] = st.session_state["editorial_editor_name"] or "Editor"
                        _persist_draft()
                        st.rerun()

                if is_failed and seg.get("glossary_errors"):
                    st.error(" | ".join(seg["glossary_errors"]))

                col_l, col_r = st.columns(2)
                with col_l:
                    st.caption("Source (Input)")
                    st.markdown(seg.get("source", ""))
                with col_r:
                    st.caption("Human-Grade Translation (Editable)")
                    # What is typed here is taken over by `_keep_typed_corrections` at the start of the next run.
                    if sid not in st.session_state:
                        st.session_state[sid] = str(seg.get("target") or "")
                    st.text_area(
                        f"Translation {sid}",
                        key=sid,
                        label_visibility="collapsed",
                        height=110,
                    )
                if seg.get(MACHINE_TARGET):
                    _render_term_suggestions(_suggestions(segments, sid), segments, accept=_add_term, persist=_persist_draft)

        st.divider()
        if st.button("➡️ Next Stage: 3. Glossary & RAG Consistency", type="primary", key="ed_s2_next"):
            _persist_draft()
            _go_to_stage("glossary")

    # =========================================================================
    # STAGE 3: GLOSSARY & OFFLINE BOOK RAG CONSISTENCY
    # =========================================================================
    elif active_stage == "glossary":
        st.markdown("#### 3. Locked Book Glossary & Offline RAG Consistency")
        st.caption("Lock each key term 1-to-1 so DigitalOcean AI and human editors keep terminology 100% uniform across chapters.")

        if _terms is not None:
            _render_editions(_terms, _term_place)
        open_suggestions = _suggestions(segments)
        if open_suggestions:
            st.markdown("**Terms from your corrections**")
            _render_term_suggestions(open_suggestions, segments, accept=_add_term, persist=_persist_draft)

        seed_rows = glossary or [{"source_term": "", "target_term": "", "notes": ""}]
        # A new key for new terms: the table keeps the changes of the user by row number.
        seed_key = hashlib.sha1(repr(seed_rows).encode()).hexdigest()[:10]
        edited_df = st.data_editor(
            seed_rows,
            num_rows="dynamic",
            width="stretch",
            key=f"ed_glossary_editor_{seed_key}",
            column_config={
                "source_term": st.column_config.TextColumn("Source Term"),
                "target_term": st.column_config.TextColumn("Locked Translation"),
                "notes": st.column_config.TextColumn("Context / Cultural Note"),
            },
        )

        g1, g2, g3 = st.columns([1.4, 1.5, 1.5])
        with g1:
            if st.button("💾 Save & Verify Glossary", type="primary", width="stretch", key="ed_save_gl_v2"):
                _save_glossary(edited_df.to_dict("records") if hasattr(edited_df, "to_dict") else list(edited_df))
                _persist_draft()
                st.toast(f"Saved {len(st.session_state['editorial_glossary'])} locked term(s).")
                st.rerun()

        with g2:
            if _rag_engine is not None and _tenant_ctx is not None:
                if st.button("📥 Pull Glossary from Offline Book RAG", width="stretch", key="ed_pull_rag_gl_v2"):
                    try:
                        rag_terms = _rag_engine.list_glossary(
                            str(_tenant_ctx.tenant_id),
                            book_context=_book["context"],
                            target_lang=default_target_lang,
                            limit=500,
                        )
                        _save_glossary(
                            list(glossary)
                            + [
                                {"source_term": r["source_term"], "target_term": r["target_term"], "notes": "From Offline Book RAG"}
                                for r in rag_terms
                            ]
                        )
                        st.rerun()
                    except Exception as exc:
                        st.error(f"RAG load failed: {sanitize_error_message(exc)}")

        failed_segs = [s for s in segments if s.get("status") == "failed"]
        with g3:
            if failed_segs and st.button(
                f"⚡ Auto-Fix {len(failed_segs)} Glossary Drift(s) with DO AI",
                type="primary",
                width="stretch",
                disabled=not can_run_do_ai,
                key="ed_fix_gl_do_btn",
            ):
                pbar = st.progress(0.0, text="Fixing glossary mismatches with DigitalOcean AI...")
                for i, seg in enumerate(failed_segs, start=1):
                    pbar.progress(i / max(1, len(failed_segs)), text=f"Fixing {seg['id']}...")
                    ir = improve_segment_with_do_ai(
                        seg,
                        target_lang=default_target_lang,
                        author_voice=st.session_state["editorial_author_voice"],
                        genre=st.session_state["editorial_genre"],
                        glossary=glossary,
                        improvement_goal="Fix locked glossary terms strictly: " + "; ".join(seg.get("glossary_errors") or []),
                        preferred_model=chosen_do_model,
                    )
                    seg.update(ir["segment"])
                pbar.progress(1.0, text="Glossary repair complete!")
                _persist_draft()
                st.rerun()

        if failed_segs:
            st.error(f"{len(failed_segs)} segment(s) currently violate locked glossary terms:")
            for fs in failed_segs[:12]:
                st.markdown(f"- 🔴 **`{fs['id']}`**: {'; '.join(fs.get('glossary_errors') or [])}")

        st.divider()
        if st.button("➡️ Next Stage: 4. Human Review & Chances to Improve", type="primary", key="ed_s3_next"):
            _go_to_stage("review")

    # =========================================================================
    # STAGE 4: HUMAN REVIEW & RANKED "CHANCES TO IMPROVE"
    # =========================================================================
    elif active_stage == "review":
        st.markdown("#### 4. Chances to Improve Translation & Human Read-Aloud Sign-Off")
        if not segments:
            st.info("Load a book first.")
            return

        # Ranked "Chances to Improve" Panel
        opps = find_improvement_opportunities(segments, glossary, target_lang=default_target_lang)
        with st.container(border=True):
            oc1, oc2 = st.columns([2.5, 1.5])
            with oc1:
                st.markdown(f"##### 💡 Chances to Improve Translation ({len(opps)} Opportunity(s) Detected)")
                st.caption(
                    "System scans every word for robotic MT calques, leaked English words, missing numbers, "
                    "glossary drift, and readability friction."
                )
            with oc2:
                if opps and st.button(
                    f"🚀 Auto-Improve All with DO AI ({len(opps)})",
                    type="primary",
                    width="stretch",
                    disabled=not can_run_do_ai,
                    key="ed_auto_improve_all_opps",
                ):
                    pbar = st.progress(0.0, text="Improving flagged segments with DigitalOcean AI...")
                    res = improve_flagged_segments_with_ai(
                        segments,
                        target_lang=default_target_lang,
                        glossary=glossary,
                        author_voice=st.session_state["editorial_author_voice"],
                        genre=st.session_state["editorial_genre"],
                        chapter_styles=st.session_state["editorial_chapter_styles"],
                        preferred_model=chosen_do_model,
                        progress_cb=lambda c, t, m: pbar.progress(min(1.0, c / max(1, t)), text=m),
                    )
                    st.session_state["segments"] = res["segments"]
                    st.session_state["editorial_last_engine"] = res["engine_used"]
                    st.session_state["editorial_benchmark_report"] = None
                    st.session_state["ed_last_batch_diffs"] = res["diffs"][:10]
                    pbar.progress(1.0, text=f"Improved {res['improved_count']} segment(s)!")
                    _persist_draft()
                    st.rerun()

            if opps:
                st.dataframe(
                    [
                        {
                            "Segment": o["segment_id"],
                            "Ch": o["chapter"],
                            "Severity": o["severity"],
                            "Category": o["category"],
                            "Finding": o["reason"],
                            "Recommended Fix": o["action_hint"],
                        }
                        for o in opps[:30]
                    ],
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.success("✅ Zero robotic patterns, leaks, or numeric errors detected — prose is clean!")

        # Human Editor Sign-Off
        st.markdown("##### 👤 Human Editor Sign-Off")
        st.session_state["editorial_editor_name"] = st.text_input(
            "Editor Name (appears on Editorial Transparency Card)",
            value=st.session_state["editorial_editor_name"],
            key="ed_reviewer_name_v2",
        )
        metrics = compute_review_metrics(segments, chapter_reviews, st.session_state["editorial_editor_name"])
        m1, m2, m3 = st.columns(3)
        m1.metric("Edited / Polished %", f"{metrics['edit_percentage']}%")
        m2.metric("Edited Segments", f"{metrics['edited_segments']} / {metrics['total_segments']}")
        m3.metric("Chapters Read Aloud", f"{metrics['chapters_read_aloud']} / {len(metrics['chapters'])}")

        for ch in sorted({int(s.get("chapter", 1)) for s in segments}):
            rev = chapter_reviews.setdefault(ch, {"read_aloud": False, "notes": ""})
            with st.container(border=True):
                rc1, rc2 = st.columns([1.2, 2.5])
                with rc1:
                    st.markdown(f"**Chapter {ch}**")
                    rev["read_aloud"] = st.checkbox(
                        "I read this chapter aloud.",
                        value=bool(rev.get("read_aloud")),
                        key=f"ed_read_aloud_v2_{ch}",
                    )
                with rc2:
                    rev["notes"] = st.text_area(
                        "Cultural / Idiom / Voice Notes",
                        value=str(rev.get("notes") or ""),
                        key=f"ed_ch_notes_v2_{ch}",
                        height=68,
                    )

        st.divider()
        if st.button("➡️ Next Stage: 5. System Benchmark & AI Critic Gate", type="primary", key="ed_s4_next"):
            _persist_draft()
            _go_to_stage("benchmark")

    # =========================================================================
    # STAGE 5: SYSTEM BENCHMARK COMPARISON & DIGITALOCEAN AI CRITIC
    # =========================================================================
    elif active_stage == "benchmark":
        st.markdown("#### 5. System Benchmark Comparison & DigitalOcean AI Critic Gate")
        if not segments:
            st.info("Load a book first.")
            return

        b1, b2, b3 = st.columns([1.8, 1.5, 1.5])
        with b1:
            use_do_critic = st.checkbox(
                f"Include DigitalOcean AI Critic (`{chosen_do_model}`)",
                value=True,
                key="ed_bm_use_critic",
            )
        with b2:
            if st.button(
                "🔬 Run System Benchmark Audit",
                type="primary",
                width="stretch",
                key="ed_run_benchmark_btn",
            ):
                pbar = st.progress(0.0, text="Benchmarking Input vs Output across all chapters & words...")
                bm_bundle = segments_to_benchmark_bundle(
                    segments,
                    target_lang=default_target_lang,
                    book_title=st.session_state["editorial_book_title"],
                )
                rep = run_book_deliverable_benchmark(
                    bm_bundle,
                    model_name=chosen_do_model,
                    use_ai_critic=use_do_critic,
                    pass_threshold=EDITORIAL_BENCHMARK_TARGETS["overall_score"],
                    progress_cb=lambda f, m: pbar.progress(min(1.0, float(f)), text=m),
                )
                st.session_state["editorial_benchmark_report"] = rep
                pbar.progress(1.0, text=f"Benchmark complete: {rep['overall_score']}/100 ({rep['grade']})")
                st.rerun()
        with b3:
            if isinstance(bm_rep, dict) and not bm_rep.get("passed"):
                if st.button(
                    "⚡ Auto-Improve Flagged & Re-Benchmark",
                    type="primary",
                    width="stretch",
                    disabled=not can_run_do_ai,
                    key="ed_bm_autofix_btn",
                ):
                    pbar = st.progress(0.0, text="Auto-improving flagged segments with DigitalOcean AI...")
                    res = improve_flagged_segments_with_ai(
                        segments,
                        target_lang=default_target_lang,
                        glossary=glossary,
                        author_voice=st.session_state["editorial_author_voice"],
                        genre=st.session_state["editorial_genre"],
                        chapter_styles=st.session_state["editorial_chapter_styles"],
                        preferred_model=chosen_do_model,
                        progress_cb=lambda c, t, m: pbar.progress(min(0.7, 0.7 * c / max(1, t)), text=m),
                    )
                    st.session_state["segments"] = res["segments"]
                    bm_bundle = segments_to_benchmark_bundle(
                        res["segments"],
                        target_lang=default_target_lang,
                        book_title=st.session_state["editorial_book_title"],
                    )
                    rep = run_book_deliverable_benchmark(
                        bm_bundle,
                        model_name=chosen_do_model,
                        use_ai_critic=use_do_critic,
                        pass_threshold=EDITORIAL_BENCHMARK_TARGETS["overall_score"],
                        progress_cb=lambda f, m: pbar.progress(min(1.0, 0.7 + 0.3 * float(f)), text=m),
                    )
                    st.session_state["editorial_benchmark_report"] = rep
                    _persist_draft()
                    st.rerun()

        if isinstance(bm_rep, dict):
            score = int(bm_rep.get("overall_score", 0))
            grade = str(bm_rep.get("grade", "B"))
            passed = bool(bm_rep.get("passed", False))
            pillars = bm_rep.get("pillars") or {}
            aic = bm_rep.get("ai_critic") or {}

            bg = "#ecfdf5" if passed else "#fffbeb"
            bd = "#10b981" if passed else "#f59e0b"
            fg = "#065f46" if passed else "#92400e"
            st.markdown(
                f"<div style='background:{bg};border:1.5px solid {bd};border-radius:10px;padding:14px 18px;color:{fg};margin:8px 0;'>"
                f"<div style='font-size:16px;font-weight:700;'>{'🏆 CERTIFIED HUMAN-GRADE' if passed else '⚠️ BELOW SYSTEM BENCHMARK'} · "
                f"Grade {grade} ({score}/100) — {html_lib.escape(str(bm_rep.get('grade_label', '')))}</div>"
                f"<div style='font-size:13px;margin-top:4px;'>Input: <b>{bm_rep.get('total_input_words', 0):,} words</b> → "
                f"Output: <b>{bm_rep.get('total_output_words', 0):,} words</b> · "
                f"AI Critic: <b>{html_lib.escape(str(aic.get('verdict', 'System Audit')))}</b></div></div>",
                unsafe_allow_html=True,
            )

            # Target vs Actual Benchmark Comparison Table
            st.markdown("**📊 System Benchmark Target vs. Your Book**")
            bench_rows = [
                ("Overall Publication Score", EDITORIAL_BENCHMARK_TARGETS["overall_score"], score),
                ("Translation Completeness", EDITORIAL_BENCHMARK_TARGETS["completeness"], int(pillars.get("completeness", 0))),
                ("Factual & Numeric Integrity", EDITORIAL_BENCHMARK_TARGETS["factual_integrity"], int(pillars.get("factual_integrity", 0))),
                ("Word-by-Word Human Readability", EDITORIAL_BENCHMARK_TARGETS["word_readability"], int(pillars.get("word_readability", 0))),
                ("Human Naturalness & Burstiness", EDITORIAL_BENCHMARK_TARGETS["human_naturalness"], int(pillars.get("human_naturalness", 0))),
                ("Structural & Layout Parity", EDITORIAL_BENCHMARK_TARGETS["structural_parity"], int(pillars.get("structural_parity", 0))),
            ]
            st.dataframe(
                [
                    {
                        "Benchmark Dimension": name,
                        "System Target": f">= {tgt}/100",
                        "Your Book": f"{act}/100",
                        "Delta": f"{act - tgt:+d}",
                        "Status": "✅ Meets Benchmark" if act >= tgt else "⚠️ Below Target",
                    }
                    for name, tgt, act in bench_rows
                ],
                width="stretch",
                hide_index=True,
            )

            if aic.get("used_ai"):
                st.success(
                    f"**🤖 DigitalOcean AI Critic (`{aic.get('model')}`):** {aic.get('verdict')} · "
                    f"Human-Likeness: **{aic.get('human_likeness_score')}/100** · "
                    f"Meaning Fidelity: **{aic.get('meaning_fidelity_score')}/100**\n\n"
                    f"{aic.get('editor_summary', '')}"
                )
                for note in aic.get("flagged_notes") or []:
                    st.caption(f"• {note}")

        # Pre-Export QA + Rhythm + Originality in clean expander
        with st.expander("📋 Detailed Pre-Export QA, Chapter Rhythm & Originality Report", expanded=False):
            rhythm = analyze_chapter_rhythm(segments)
            if rhythm["uniform_rhythm_warning"]:
                st.warning(rhythm["warning_message"])
            qa = run_pre_export_qa(segments, glossary)
            nat = run_naturalness_and_originality_audit(segments)
            q1, q2, q3, q4 = st.columns(4)
            q1.metric("QA Score", f"{qa['qa_score']}/100")
            q2.metric("Critical", qa["counts_by_severity"]["Critical"])
            q3.metric("Naturalness", f"{nat['naturalness_score']}/100")
            q4.metric("Originality", f"{nat['originality']['originality_score']}/100")
            if qa["issues"]:
                st.dataframe(qa["issues"], width="stretch", hide_index=True)

        st.divider()
        if st.button("➡️ Next Stage: 6. Universal Output Viewer & Publish", type="primary", key="ed_s5_next"):
            _go_to_stage("publish")

    # =========================================================================
    # STAGE 6: UNIVERSAL MULTI-FORMAT OUTPUT VIEWER & PUBLISH TO LIBRARY
    # =========================================================================
    elif active_stage == "publish":
        st.markdown("#### 6. Universal Output Viewer, Standards Verification & Publish")
        if not segments:
            st.info("Load a book first.")
            return

        metrics = compute_review_metrics(segments, chapter_reviews, st.session_state["editorial_editor_name"])
        qa = run_pre_export_qa(segments, glossary)
        engine_label = st.session_state.get("editorial_last_engine") or f"{do_bar['active_provider']}:{chosen_do_model}"
        card = build_transparency_card(
            engine_used=str(engine_label),
            editor_name=st.session_state["editorial_editor_name"],
            edit_percentage=metrics["edit_percentage"],
            qa_score=qa["qa_score"],
        )

        # Transparency Card
        with st.container(border=True):
            st.markdown(f"##### 📜 {card['statement']}")
            tc1, tc2, tc3, tc4, tc5 = st.columns(5)
            tc1.metric("AI Engine", card["engine_used"])
            tc2.metric("Human Editor", card["editor_name"])
            tc3.metric("Edit %", f"{card['edit_percentage']}%")
            tc4.metric("Benchmark", f"{pipe_state['benchmark_score']}/100")
            tc5.metric("Date", card["date"])

        if not metrics["can_export"]:
            st.warning("Publishing is gated until Human Review sign-off is complete:")
            for reason in metrics["block_reasons"]:
                st.write(f"- {reason}")
            if st.button("← Return to Stage 4: Human Review", type="primary", key="ed_back_to_review"):
                _go_to_stage("review")
            return

        ordered = export_ordered_segments(segments)
        book_title = st.session_state["editorial_book_title"]
        orig_css = st.session_state["editorial_original_css"]
        # The human editor is named on the transparency card. The author is who wrote the book.
        edition = Edition()
        if _tenant_ctx is not None and storage_manager is not None:
            edition = EditionStore(storage_manager.base_dir / "book_editions.db").load(
                tenant_id=_tenant_ctx.tenant_id, book_context=_book["context"], language=default_target_lang
            )
        epub_details = {
            "author": edition.author,
            "language": language_tag(default_target_lang),
            "contents_title": standard_heading("contents", default_target_lang) or "Table of Contents",
        }

        def with_edition(epub: bytes) -> bytes:
            return epub if edition.faults() else add_edition_to_epub(epub, edition, language=default_target_lang)

        pages_payload = [
            {
                "page_number": idx + 1,
                "translated_text": s.get("target") or s.get("source") or "",
                "original_text": s.get("source") or "",
            }
            for idx, s in enumerate(ordered)
        ]

        # ---- Inline Universal Format Selector & Output Viewer ----
        st.markdown("##### 👁️ Inspect Final Output Before Download / Publish (Universal Standards)")
        fmt_options = {
            "pdf": "📄 PDF (for reading and checking)",
            "epub": "📚 EPUB 3 (IDPF-Validated + Embedded Noto Fonts)",
            "bilingual_epub": "🌐 Bilingual EPUB 3 (Source + Human Translation)",
            "docx": "📝 Word Document (.docx · OOXML Standards)",
            "html": "🖥️ HTML5 Semantic Web Book (.html)",
            "xlsx": "📊 Excel Bilingual QA Sheet (.xlsx)",
        }
        vf1, vf2 = st.columns([2.2, 1.3])
        with vf1:
            sel_fmt = st.selectbox(
                "Select Universal Format to Preview & Download",
                options=list(fmt_options.keys()),
                format_func=lambda k: fmt_options[k],
                key="ed_pub_view_fmt",
            )

        # Build artifact bytes (cached by content fingerprint + format)
        fp = hashlib.sha1(
            "\n".join(f"{s['id']}:{s.get('target') or ''}" for s in ordered).encode("utf-8", errors="replace")
        ).hexdigest()[:12]
        ckey = f"{book_title}|{default_target_lang}|{sel_fmt}|{fp}|{edition}"
        cart = st.session_state.get("_ed_pub_viewer_art")
        if not isinstance(cart, dict) or cart.get("ckey") != ckey:
            from services.file_naming import build_standard_output_filename

            _ed_stage = "HUMAN-CERTIFIED" if pipe_state["benchmark_passed"] else "PROOFREAD"
            with st.spinner(f"Building standards-compliant {sel_fmt.upper()} output..."):
                if sel_fmt == "epub":
                    b_bytes = with_edition(build_epub3_bytes(
                        ordered, title=book_title, **epub_details,
                        bilingual=False, original_css=orig_css, transparency_card=card,
                    ))
                    val = validate_epub_bytes(b_bytes)
                    ep_fname = build_standard_output_filename(
                        book_title, source_lang=_source_lang, target_lang=default_target_lang,
                        stage="EPUB3-FINAL", ext="epub",
                    )
                    cart = {
                        "ckey": ckey, "bytes": b_bytes, "filename": ep_fname,
                        "mime": "application/epub+zip", "validation": val,
                    }
                elif sel_fmt == "bilingual_epub":
                    b_bytes = build_epub3_bytes(
                        ordered, title=f"{book_title} (Bilingual)", **epub_details,
                        bilingual=True, original_css=orig_css, transparency_card=card,
                    )
                    val = validate_epub_bytes(b_bytes)
                    bi_fname = build_standard_output_filename(
                        book_title, source_lang=_source_lang, target_lang=default_target_lang,
                        stage="BILINGUAL-EPUB3", ext="epub",
                    )
                    cart = {
                        "ckey": ckey, "bytes": b_bytes, "filename": bi_fname,
                        "mime": "application/epub+zip", "validation": val,
                    }
                else:
                    art = render_structured_document(
                        pages_payload, output_format=sel_fmt, doc_stem=book_title,
                        target_lang=default_target_lang, book_title=book_title,
                        stage="BILINGUAL-QA" if sel_fmt == "xlsx" else _ed_stage,
                    )
                    cart = {
                        "ckey": ckey, "bytes": art["bytes"], "filename": art["filename"],
                        "mime": art["mime"], "validation": {"valid": True, "errors": []},
                    }
                st.session_state["_ed_pub_viewer_art"] = cart

        with vf2:
            st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
            st.info(
                f"📖 **Inspect-Only Preview** (`{cart['filename']}`) — "
                "Publish to **📚 Book Library** below to download."
            )

        if cart.get("validation") and not cart["validation"].get("valid"):
            st.error("EPUB 3 validation errors: " + "; ".join(cart["validation"].get("errors") or []))
        elif sel_fmt in ("epub", "bilingual_epub"):
            st.success("✅ EPUB 3.2 IDPF structure & Noto font embedding validated.")

        # Render live preview
        pg_key = f"ed_pub_viewer_pg_{sel_fmt}"
        cur_pg = int(st.session_state.get(pg_key, 1))
        preview = extract_structured_preview(cart["bytes"], cart["filename"], page_number=cur_pg, dpi=130)
        tot_pg = max(1, int(preview.get("page_count", 1)))
        if tot_pg > 1:
            p1, p2, p3 = st.columns([1, 2, 1])
            with p1:
                if st.button("◀ Prev", disabled=cur_pg <= 1, width="stretch", key=f"ed_pv_prev_{sel_fmt}"):
                    st.session_state[pg_key] = max(1, cur_pg - 1)
                    st.rerun()
            with p2:
                st.markdown(
                    f"<div style='text-align:center;padding-top:6px;font-weight:600;'>"
                    f"Page {preview.get('page_number', cur_pg)} of {tot_pg}</div>",
                    unsafe_allow_html=True,
                )
            with p3:
                if st.button("Next ▶", disabled=cur_pg >= tot_pg, width="stretch", key=f"ed_pv_next_{sel_fmt}"):
                    st.session_state[pg_key] = min(tot_pg, cur_pg + 1)
                    st.rerun()

        pkind = preview.get("kind", "text")
        if pkind == "pdf" and preview.get("png_bytes"):
            st.image(preview["png_bytes"], caption=f"{cart['filename']} — Page {preview.get('page_number', 1)}/{tot_pg}", width="stretch")
        elif pkind == "html":
            from services.reconnect_manager import render_html_iframe
            render_html_iframe(st, preview.get("html", ""), height=540)
        elif pkind == "xlsx":
            st.dataframe(preview.get("rows") or [], width="stretch")
        else:
            body_txt = preview.get("text_preview", "")
            vdir = "rtl" if default_target_lang in ("urd", "ara") else "ltr"
            st.markdown(
                f"<div style='background:#ffffff;color:#111827;padding:24px 30px;border:1px solid #cbd5e1;"
                f"border-radius:8px;max-height:520px;overflow-y:auto;direction:{vdir};"
                f"text-align:justify;line-height:1.75;font-family:Noto Serif,Georgia,serif;'>"
                f"{html_lib.escape(body_txt).replace(chr(10), '<br/>')}</div>",
                unsafe_allow_html=True,
            )

        # ---- Publish to Book Library + Next Action ----
        if _tenant_ctx is not None and storage_manager is not None:
            st.divider()
            pub1, pub2 = st.columns([2.2, 1.3])
            with pub1:
                if st.button(
                    "💾 Publish Certified Book to 📚 Book Library (EPUB 3 + PDF)",
                    type="primary",
                    width="stretch",
                    key="ed_save_to_book_lib_btn",
                ):
                    try:
                        from services.file_naming import build_standard_output_filename
                        from services.local_document_loader import save_editor_bundle_to_book_folder
                        from services.storage_manager import atomic_write_bytes, resolve_within, sanitize_stem
                        from services.tenant_context import tenant_job_scope

                        clean_bk = sanitize_stem(book_title or "klingua_book")
                        epub_pub = with_edition(build_epub3_bytes(
                            ordered, title=book_title, **epub_details,
                            bilingual=False, original_css=orig_css, transparency_card=card,
                        ))
                        ep_std_name = build_standard_output_filename(
                            book_title, source_lang=_source_lang, target_lang=default_target_lang,
                            stage="EPUB3-FINAL", ext="epub",
                        )
                        with tenant_job_scope(_tenant_ctx):
                            bdir = resolve_within(storage_manager.get_tenant_root(_tenant_ctx), "books", clean_bk)
                            bdir.mkdir(parents=True, exist_ok=True)
                            ep_path = resolve_within(bdir, ep_std_name)
                            atomic_write_bytes(ep_path, epub_pub)
                        ed_bundle = {
                            "doc_stem": clean_bk,
                            "book_context": clean_bk,
                            "target_lang": default_target_lang,
                            "benchmark_report": bm_rep,
                            "proofreading_complete": True,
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
                        st.success(f"Published `{ep_std_name}` and `{sv_pdf['filename']}` into **📚 Book Library**{sp_note}.")
                    except Exception as sv_exc:
                        st.error(f"Could not save to Book Library: {sanitize_error_message(sv_exc)}")
            with pub2:
                if st.button("📚 Open Book Library →", width="stretch", key="ed_goto_library_btn"):
                    from services.ui_navigation import request_tab_navigation
                    request_tab_navigation(st.session_state, "books")
                    st.rerun()
