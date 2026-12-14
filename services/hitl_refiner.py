"""
services/hitl_refiner.py
------------------------
Human-in-the-Loop (HITL) Pre-Download Prompt Validation & Live Output Rebuild Engine.

Lets the user inspect the generated output, submit a natural-language correction prompt
(for the current page or a selected page range), review a word-level XSS-safe diff +
Readability Score + Safety Gate check, accept or retry, undo via revision history, and
rebuild the final downloadable artifact in-place before downloading.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import copy
import difflib
import html as html_lib
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from exporters.format_writers import SUPPORTED_OUTPUT_FORMATS, render_structured_document
from exporters.universal_exact_exporter import export_exact_pdf_copy
from services.enhance_safety_checker import EnhanceSafetyChecker
from services.local_ai_formatter import local_ai_correct_text
from services.publishing_pipeline import score_human_readability


def build_xss_safe_word_diff_html(before_text: str, after_text: str) -> str:
    """Builds a compact, XSS-safe word-level inline HTML diff (green inserts, red deletes)."""
    a_tokens = (before_text or "").split()
    b_tokens = (after_text or "").split()
    sm = difflib.SequenceMatcher(None, a_tokens, b_tokens)
    parts: List[str] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            parts.append(html_lib.escape(" ".join(a_tokens[i1:i2])))
        elif tag == "delete":
            removed = html_lib.escape(" ".join(a_tokens[i1:i2]))
            parts.append(
                f'<del style="background:#fee2e2;color:#991b1b;padding:1px 3px;border-radius:3px;">{removed}</del>'
            )
        elif tag == "insert":
            added = html_lib.escape(" ".join(b_tokens[j1:j2]))
            parts.append(
                f'<ins style="background:#dcfce7;color:#166534;padding:1px 3px;border-radius:3px;text-decoration:none;">{added}</ins>'
            )
        elif tag == "replace":
            removed = html_lib.escape(" ".join(a_tokens[i1:i2]))
            added = html_lib.escape(" ".join(b_tokens[j1:j2]))
            parts.append(
                f'<del style="background:#fee2e2;color:#991b1b;padding:1px 3px;border-radius:3px;">{removed}</del> '
                f'<ins style="background:#dcfce7;color:#166534;padding:1px 3px;border-radius:3px;text-decoration:none;">{added}</ins>'
            )
    return (
        '<div style="font-family:system-ui,sans-serif;line-height:1.7;padding:10px 12px;'
        'border:1px solid #e2e8f0;border-radius:8px;background:#ffffff;color:#111827;">'
        + " ".join(p for p in parts if p)
        + "</div>"
    )


class HitlRevisionHistory:
    """In-memory per-session revision stack (max 10 snapshots) supporting instant undo."""

    def __init__(self, max_revisions: int = 10) -> None:
        self._max_revisions = max(2, int(max_revisions))
        self._stack: List[Dict[str, Any]] = []

    def push(self, pages: Sequence[Dict[str, Any]], label: str = "Revision") -> int:
        snapshot = {
            "version": len(self._stack) + 1,
            "label": str(label or "Revision")[:80],
            "pages": copy.deepcopy(list(pages)),
        }
        self._stack.append(snapshot)
        if len(self._stack) > self._max_revisions:
            self._stack = self._stack[-self._max_revisions :]
        return snapshot["version"]

    @property
    def count(self) -> int:
        return len(self._stack)

    @property
    def can_undo(self) -> bool:
        return len(self._stack) >= 2

    def current(self) -> Optional[List[Dict[str, Any]]]:
        if not self._stack:
            return None
        return copy.deepcopy(self._stack[-1]["pages"])

    def undo(self) -> Optional[List[Dict[str, Any]]]:
        if len(self._stack) < 2:
            return None
        self._stack.pop()
        return copy.deepcopy(self._stack[-1]["pages"])

    def history_labels(self) -> List[str]:
        return [f"v{item['version']}: {item['label']}" for item in self._stack]


def apply_hitl_prompt_correction(
    pages: Sequence[Dict[str, Any]],
    *,
    user_prompt: str,
    page_numbers: Optional[Sequence[int]] = None,
    target_lang: str = "hin",
    model_name: str = "qwen2.5:1.5b-instruct",
    rag_context: str = "",
    base_url: Optional[str] = None,
    transport_fn: Optional[Callable[[Dict[str, Any]], str]] = None,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> Dict[str, Any]:
    """
    Runs the user's natural-language correction prompt on the selected page(s),
    returning proposed updated pages, word-level XSS-safe diffs, readability score deltas,
    and EnhanceSafetyChecker flags — WITHOUT mutating the caller's pages until accepted.
    """
    clean_prompt = (user_prompt or "").strip()
    if not clean_prompt:
        raise ValueError("Please enter a correction prompt describing what you want changed.")

    proposed_pages = [copy.deepcopy(dict(p)) for p in pages]
    if not proposed_pages:
        return {
            "proposed_pages": [],
            "diffs": [],
            "changed_pages": 0,
            "engine_used": "offline_rules",
            "fallback_reason": "no_pages",
        }

    target_set = (
        {int(pn) for pn in page_numbers}
        if page_numbers
        else {int(p.get("page_number", idx + 1)) for idx, p in enumerate(proposed_pages)}
    )
    selected_indices = [
        idx
        for idx, p in enumerate(proposed_pages)
        if int(p.get("page_number", idx + 1)) in target_set
    ]

    diffs: List[Dict[str, Any]] = []
    changed_pages = 0
    engine_used = "offline_rules"
    fallback_reason = ""
    total_sel = max(1, len(selected_indices))

    for step_idx, p_idx in enumerate(selected_indices, start=1):
        pg = proposed_pages[p_idx]
        p_num = int(pg.get("page_number", p_idx + 1))
        orig_src = str(pg.get("original_text") or "")
        before_txt = str(pg.get("translated_text") or pg.get("edited_text") or "").strip()

        if not before_txt:
            if progress_cb:
                progress_cb(step_idx, total_sel)
            continue

        q_before = score_human_readability(orig_src, before_txt, target_lang=target_lang)
        res = local_ai_correct_text(
            before_txt,
            target_lang=target_lang,
            model_name=model_name,
            correction_mode="custom",
            custom_instruction=clean_prompt,
            rag_context=rag_context,
            base_url=base_url,
            transport_fn=transport_fn,
        )
        after_txt = str(res.get("text") or before_txt).strip()
        engine_used = str(res.get("engine") or engine_used)
        if res.get("fallback_reason"):
            fallback_reason = str(res["fallback_reason"])

        safety = EnhanceSafetyChecker.check_safety(
            source_text=before_txt,
            current_text=before_txt,
            enhanced_text=after_txt,
            target_lang=target_lang,
        )
        q_after = score_human_readability(orig_src, after_txt, target_lang=target_lang)
        diff_html = build_xss_safe_word_diff_html(before_txt, after_txt)

        changed = after_txt != before_txt
        if changed:
            pg["translated_text"] = after_txt
            pg["readability_score"] = q_after["score"]
            pg["readability_grade"] = q_after["grade"]
            pg["readability_flags"] = q_after["flags"]
            pg["hitl_refined"] = True
            changed_pages += 1

        diffs.append(
            {
                "page_number": p_num,
                "before_text": before_txt,
                "after_text": after_txt,
                "changed": changed,
                "diff_html": diff_html,
                "score_before": q_before["score"],
                "score_after": q_after["score"],
                "grade_after": q_after["grade"],
                "safety_valid": bool(safety.get("is_valid", True)),
                "safety_flags": list(safety.get("flags") or []),
            }
        )
        if progress_cb:
            progress_cb(step_idx, total_sel)

    return {
        "proposed_pages": proposed_pages,
        "diffs": diffs,
        "changed_pages": changed_pages,
        "engine_used": engine_used,
        "fallback_reason": fallback_reason,
    }


def rebuild_validated_output(
    pages: Sequence[Dict[str, Any]],
    *,
    output_format: str = "pdf",
    target_lang: str = "hin",
    doc_stem: str = "document",
    book_title: str = "",
    source_pdf_path: Optional[str] = None,
    exact_pdf_mode: bool = False,
    existing_bytes: Optional[bytes] = None,
) -> Dict[str, Any]:
    """
    Rebuilds the downloadable output file from human-validated pages so the user can
    immediately re-inspect the updated artifact in the viewer and download it.
    Preserves embedded photos/scanned pages instead of overwriting them with blank white text-only PDFs.
    """
    fmt = (output_format or "pdf").strip().lower().lstrip(".")
    if fmt == "htm":
        fmt = "html"

    if exact_pdf_mode and fmt == "pdf":
        if source_pdf_path and Path(str(source_pdf_path)).is_file():
            return export_exact_pdf_copy(
                str(source_pdf_path),
                translated_pages=pages,
                target_lang=target_lang,
                doc_stem=doc_stem,
            )
        if existing_bytes and bytes(existing_bytes).startswith(b"%PDF"):
            return export_exact_pdf_copy(
                bytes(existing_bytes),
                translated_pages=pages,
                target_lang=target_lang,
                doc_stem=doc_stem,
            )

    if fmt not in SUPPORTED_OUTPUT_FORMATS:
        fmt = "pdf"

    return render_structured_document(
        pages,
        output_format=fmt,
        target_lang=target_lang,
        doc_stem=doc_stem,
        book_title=book_title or doc_stem.replace("_", " "),
        source_pdf_path=source_pdf_path,
        include_images=True,
    )
