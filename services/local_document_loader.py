"""
services/local_document_loader.py
---------------------------------
Phase 8: Tenant-Isolated Local Book Folder Loader & Saver for the Proofreading Studio.

Allows users to:
1. Browse editable files (`.pdf`, `.txt`, `.md`, `.json`) strictly inside their own
   `tenants/<tenant_id>/books/` and `tenants/<tenant_id>/jobs/*/exports/` directories.
2. Load any verified tenant file into the Proofreading Studio's `processed_bundle` format.
3. Save edited & formatted pages back into `tenants/<tenant_id>/books/<book_context>/`
   in PDF, TXT, or Markdown format.

Fail-closed security:
- Rejects any `..` traversal or cross-tenant path via `storage_manager.verify_path_ownership()`
  and `resolve_within()`.
- 100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

logger = logging.getLogger(__name__)

import pymupdf

from config.languages import DEFAULT_SOURCE_LANGUAGE, DEFAULT_TARGET_LANGUAGE, SUPPORTED_LANGUAGES
from exporters.format_writers import SUPPORTED_OUTPUT_FORMATS, render_structured_document
from exporters.pdf_reconstructor import run_pdf_export_job
from extractors.universal_parser import parse_document_to_pages, synthesize_reference_pdf_from_pages
from services.document_model import extract_pdf_pages_structured
from services.proofreading_suggester import generate_offline_suggestions
from services.storage_manager import (
    PathTraversalError,
    StorageManager,
    atomic_write_bytes,
    resolve_within,
    sanitize_stem,
)
from services.tenant_context import TenantJobContext, tenant_job_scope
from translation.language_detector import detect_language_from_text

EDITABLE_LOCAL_EXTENSIONS: Tuple[str, ...] = (".pdf", ".txt", ".md", ".json")

_TXT_PAGE_SPLIT_RE = re.compile(r"(?:^|\n)={3,}\s*Page\s+(\d+)\s*={3,}\s*\n", re.IGNORECASE)
_MD_PAGE_SPLIT_RE = re.compile(r"(?:^|\n)##\s+Page\s+(\d+)\s*\n", re.IGNORECASE)


def list_tenant_editable_files(
    ctx: TenantJobContext,
    storage_manager: StorageManager,
) -> List[Dict[str, Any]]:
    """
    Lists editable files inside `tenants/<tenant_id>/books/` and `tenants/<tenant_id>/jobs/*/exports/`
    strictly verified to belong to `ctx.tenant_id`.
    """
    with tenant_job_scope(ctx):
        tenant_root = storage_manager.get_tenant_root(ctx)
        entries: List[Dict[str, Any]] = []
        seen_paths: set[str] = set()

        books_root = resolve_within(tenant_root, "books")
        if books_root.is_dir():
            for fpath in sorted(books_root.rglob("*")):
                if not fpath.is_file():
                    continue
                if any(part.startswith(".") for part in fpath.relative_to(books_root).parts):
                    continue
                if fpath.suffix.lower() not in EDITABLE_LOCAL_EXTENSIONS:
                    continue
                verified = storage_manager.verify_path_ownership(fpath, context=ctx, require_job=False)
                resolved_str = str(verified)
                if resolved_str in seen_paths:
                    continue
                seen_paths.add(resolved_str)
                rel = verified.relative_to(books_root)
                book_ctx = rel.parts[0] if len(rel.parts) > 1 else sanitize_stem(verified.stem)
                entries.append({
                    "path": resolved_str,
                    "display_label": f"📚 books/{rel.as_posix()}",
                    "filename": verified.name,
                    "extension": verified.suffix.lower(),
                    "book_context": book_ctx,
                    "size_kb": round(verified.stat().st_size / 1024.0, 1),
                    "source_group": "books",
                })

        jobs_root = resolve_within(tenant_root, "jobs")
        if jobs_root.is_dir():
            for exp_dir in sorted(jobs_root.glob("*/exports")):
                if not exp_dir.is_dir():
                    continue
                for fpath in sorted(exp_dir.iterdir()):
                    if not fpath.is_file() or fpath.suffix.lower() not in EDITABLE_LOCAL_EXTENSIONS:
                        continue
                    verified = storage_manager.verify_path_ownership(fpath, context=ctx, require_job=False)
                    resolved_str = str(verified)
                    if resolved_str in seen_paths:
                        continue
                    seen_paths.add(resolved_str)
                    entries.append({
                        "path": resolved_str,
                        "display_label": f"📄 exports/{verified.parent.parent.name}/{verified.name}",
                        "filename": verified.name,
                        "extension": verified.suffix.lower(),
                        "book_context": sanitize_stem(verified.stem),
                        "size_kb": round(verified.stat().st_size / 1024.0, 1),
                        "source_group": "exports",
                    })

        return entries


def _split_text_pages(raw_text: str, ext: str) -> List[Tuple[int, str]]:
    text = (raw_text or "").replace("\r\n", "\n").strip()
    if not text:
        return [(1, "")]

    pattern = _MD_PAGE_SPLIT_RE if ext == ".md" else _TXT_PAGE_SPLIT_RE
    matches = list(pattern.finditer(text))
    if matches:
        out: List[Tuple[int, str]] = []
        for idx, m in enumerate(matches):
            p_num = int(m.group(1))
            start = m.end()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
            body = text[start:end].strip()
            out.append((p_num, body))
        return out

    if "--- Page Break ---" in text:
        parts = [p.strip() for p in text.split("--- Page Break ---")]
        return [(i + 1, p) for i, p in enumerate(parts)]

    return [(1, text)]


# The PDF of a book may be finished a while after its editable text was written.
_SAVED_TEXT_AGE_SECONDS = 30 * 60


def _saved_text_of_pdf(pdf: Path, page_count: int) -> Optional[Path]:
    """
    The `*_editable.json` with the original and the translation of a PDF that the app made. A PDF alone holds only
    the translation, broken into lines. None when it is not certain that both belong together, or when the PDF was
    saved again later, because it may then hold corrections that the saved text lacks.
    """
    from services.file_naming import build_standard_output_filename, parse_standard_filename

    name = parse_standard_filename(pdf.name)
    if not name["is_standard"]:
        return None
    found = []
    for path in pdf.parent.glob("*_editable.json"):
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
            pages = saved["pages"]
            expected = build_standard_output_filename(
                saved["doc_stem"], source_lang=saved.get("source_lang") or "eng", target_lang=saved["target_lang"],
                stage=name["stage"], version=name["version"], date_str=name["date_iso"],
            )
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if expected == pdf.name and isinstance(pages, list) and len(pages) == page_count:
            found.append(path)
    if len(found) != 1 or pdf.stat().st_mtime > found[0].stat().st_mtime + _SAVED_TEXT_AGE_SECONDS:
        return None
    return found[0]


def load_local_file_into_editor_bundle(
    file_path: Union[str, Path],
    *,
    ctx: TenantJobContext,
    storage_manager: StorageManager,
    target_lang: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Loads a tenant-verified `.pdf`, `.txt`, `.md`, or `.json` file into a Proofreading Studio
    `processed_bundle` dict. Rejects path traversal (`..`) and cross-tenant paths fail-closed.
    """
    raw_path_str = str(file_path or "")
    if ".." in Path(raw_path_str).parts:
        raise PathTraversalError("Path traversal ('..') is forbidden.")

    with tenant_job_scope(ctx):
        verified = storage_manager.verify_path_ownership(raw_path_str, context=ctx, require_job=False)
        if not verified.is_file():
            raise FileNotFoundError(f"File not found: {verified.name}")

        ext = verified.suffix.lower()
        if ext not in EDITABLE_LOCAL_EXTENSIONS:
            raise ValueError(f"Unsupported editable file type '{ext}'. Supported: {', '.join(EDITABLE_LOCAL_EXTENSIONS)}")

        pages_list: List[Dict[str, Any]] = []
        input_pdf_path: Optional[str] = None
        detected_src = DEFAULT_SOURCE_LANGUAGE
        text_file = verified
        if ext == ".pdf":
            input_pdf_path = str(verified)
            with pymupdf.open(input_pdf_path) as pdf_doc:
                text_file = _saved_text_of_pdf(verified, len(pdf_doc)) or verified
            ext = text_file.suffix.lower()

        if ext == ".pdf":
            doc = pymupdf.open(str(verified))
            try:
                for idx in range(len(doc)):
                    page = doc[idx]
                    txt = (page.get_text("text") or "").strip()
                    rect = page.rect
                    pages_list.append({
                        "page_number": idx + 1,
                        "original_text": txt,
                        "translated_text": txt,
                        "width_pt": round(float(rect.width), 1),
                        "height_pt": round(float(rect.height), 1),
                    })
            finally:
                doc.close()
        elif ext in (".txt", ".md"):
            raw_txt = verified.read_text(encoding="utf-8", errors="replace")
            for p_num, body in _split_text_pages(raw_txt, ext):
                pages_list.append({
                    "page_number": p_num,
                    "original_text": body,
                    "translated_text": body,
                    "width_pt": 595.0,
                    "height_pt": 842.0,
                })
        elif ext == ".json":
            payload = json.loads(text_file.read_text(encoding="utf-8"))
            raw_pages = payload.get("pages") if isinstance(payload, dict) else None
            if isinstance(raw_pages, list):
                for idx, item in enumerate(raw_pages, start=1):
                    if not isinstance(item, dict):
                        continue
                    pn = int(item.get("page_number", idx))
                    orig = str(item.get("original_text") or item.get("text") or "")
                    trans = str(item.get("translated_text") or orig)
                    pages_list.append({
                        "page_number": pn,
                        "original_text": orig,
                        "translated_text": trans,
                        "width_pt": float(item.get("width_pt", 595.0)),
                        "height_pt": float(item.get("height_pt", 842.0)),
                    })
            elif isinstance(raw_pages, dict):
                for k in sorted(raw_pages.keys(), key=lambda x: int(x) if str(x).isdigit() else 0):
                    item = raw_pages[k]
                    if not isinstance(item, dict):
                        continue
                    pn = int(item.get("page_number", int(k) if str(k).isdigit() else 1))
                    orig = str(item.get("original_text") or item.get("text") or "")
                    trans = str(item.get("translated_text") or orig)
                    pages_list.append({
                        "page_number": pn,
                        "original_text": orig,
                        "translated_text": trans,
                        "width_pt": float(item.get("width_pt", 595.0)),
                        "height_pt": float(item.get("height_pt", 842.0)),
                    })
            if isinstance(payload, dict) and payload.get("target_lang") in SUPPORTED_LANGUAGES:
                target_lang = target_lang or payload["target_lang"]

        if not pages_list:
            pages_list.append({
                "page_number": 1,
                "original_text": "",
                "translated_text": "",
                "width_pt": 595.0,
                "height_pt": 842.0,
            })

        # Auto-detect language from loaded pages if not explicitly provided
        sample = "\n\n".join(p.get("translated_text", "") for p in pages_list[:5]).strip()
        resolved_tgt = target_lang if (target_lang in SUPPORTED_LANGUAGES) else DEFAULT_TARGET_LANGUAGE
        if sample and not target_lang:
            det = detect_language_from_text(sample)
            det_code = getattr(det, "language_code", None)
            if det_code in SUPPORTED_LANGUAGES:
                resolved_tgt = det_code

        # Enrich pages with Word Studio formatting defaults & offline suggestions
        export_pages_dict: Dict[str, Dict[str, Any]] = {}
        all_suggestions: List[Dict[str, Any]] = []
        default_align = "right" if resolved_tgt == "urd" else "left"
        for p in pages_list:
            pn = int(p["page_number"])
            p.setdefault("initial_translated_text", p.get("translated_text", ""))
            p.setdefault("alignment", default_align)
            p.setdefault("font_family", "Noto Serif")
            p.setdefault("font_size", 11.5)
            p.setdefault("line_spacing", 1.5)
            p.setdefault("paragraph_spacing", 6)
            p.setdefault("margin_preset", "normal")
            p.setdefault("show_header", False)
            p.setdefault("header_text", "")
            p.setdefault("show_footer", False)
            p.setdefault("footer_text", "")
            p.setdefault("show_page_numbers", True)
            p.setdefault("aligned", True)
            export_pages_dict[str(pn)] = {
                "page_number": pn,
                "translated_text": p["translated_text"],
                "alignment": p["alignment"],
                "font_size": p["font_size"],
                "line_spacing": p["line_spacing"],
            }
            all_suggestions.extend(
                generate_offline_suggestions(
                    pn,
                    p["original_text"],
                    p["translated_text"],
                    target_lang=resolved_tgt,
                )
            )

        # Infer book_context from parent folder under books/ if applicable
        doc_stem = sanitize_stem(verified.stem)
        book_context = doc_stem
        tenant_root = storage_manager.get_tenant_root(ctx)
        books_root = resolve_within(tenant_root, "books")
        try:
            rel = verified.relative_to(books_root)
            if len(rel.parts) >= 2:
                book_context = sanitize_stem(rel.parts[0])
        except ValueError:
            pass

        return {
            "job_id": ctx.job_id or f"local_{uuid.uuid4().hex[:12]}",
            "tenant_id": ctx.tenant_id,
            "user_id": ctx.user_id,
            "input_pdf_path": input_pdf_path,
            "original_filename": verified.name,
            "doc_stem": doc_stem,
            "book_context": book_context,
            "source_lang": detected_src,
            "target_lang": resolved_tgt,
            "mode": "offline",
            "page_count": len(pages_list),
            "pages": pages_list,
            "export_pages_dict": export_pages_dict,
            "suggestions": all_suggestions,
            "loaded_from_local_path": str(verified),
            "proofreading_complete": False,
        }


def save_editor_bundle_to_book_folder(
    bundle: Dict[str, Any],
    *,
    book_context: str,
    export_format: str = "pdf",
    ctx: TenantJobContext,
    storage_manager: StorageManager,
    replace_latest: bool = True,
) -> Dict[str, Any]:
    """
    Saves the edited & formatted `bundle` cleanly into
    `tenants/<tenant_id>/books/<sanitized_book_context>/` in `pdf`, `docx`, `xlsx`, `html`, `txt`, or `md` format.
    Rejects path traversal (`../`) fail-closed.
    """
    norm_fmt = (export_format or "pdf").strip().lower()
    if norm_fmt not in SUPPORTED_OUTPUT_FORMATS:
        raise ValueError(f"export_format must be one of: {', '.join(SUPPORTED_OUTPUT_FORMATS)}.")

    clean_book_ctx = sanitize_stem(book_context or bundle.get("book_context") or bundle.get("doc_stem") or "my_book")
    doc_stem = sanitize_stem(bundle.get("doc_stem") or "document")
    target_lang = str(bundle.get("target_lang") or DEFAULT_TARGET_LANGUAGE)
    pages = sorted(bundle.get("pages", []), key=lambda p: int(p.get("page_number", 0)))
    if not pages:
        raise ValueError("Cannot save an empty document bundle.")

    with tenant_job_scope(ctx):
        tenant_root = storage_manager.get_tenant_root(ctx)
        book_root_dir = resolve_within(tenant_root, "books", clean_book_ctx)
        book_dir = resolve_within(book_root_dir, target_lang) if target_lang in SUPPORTED_LANGUAGES else book_root_dir
        book_dir.mkdir(parents=True, exist_ok=True)

        if norm_fmt in ("docx", "xlsx", "html"):
            src_pdf_str = bundle.get("input_pdf_path")
            verified_src_pdf: Optional[str] = None
            if src_pdf_str and Path(src_pdf_str).is_file():
                verified_src_pdf = str(storage_manager.verify_path_ownership(src_pdf_str, context=ctx, require_job=False))
            from services.file_naming import build_standard_output_filename, resolve_stage_token

            _src_lg = str(bundle.get("source_lang") or "eng")
            _stg_tok = resolve_stage_token(bundle)
            rendered = render_structured_document(
                pages,
                output_format=norm_fmt,
                target_lang=target_lang,
                source_lang=_src_lg,
                doc_stem=doc_stem,
                book_title=clean_book_ctx.replace("_", " "),
                stage=_stg_tok,
                source_pdf_path=verified_src_pdf,
            )
            filename = rendered["filename"]
            data = rendered["bytes"]
            mime = rendered["mime"]
            out_path = resolve_within(book_dir, filename)
            atomic_write_bytes(out_path, data)
        elif norm_fmt == "txt":
            from services.file_naming import build_standard_output_filename, resolve_stage_token

            parts = []
            for p in pages:
                parts.append(f"=== Page {p['page_number']} ===\n{(p.get('translated_text') or '').strip()}\n")
            data = "\n".join(parts).encode("utf-8")
            filename = build_standard_output_filename(
                doc_stem or clean_book_ctx,
                source_lang=str(bundle.get("source_lang") or "eng"),
                target_lang=target_lang,
                stage=resolve_stage_token(bundle),
                ext="txt",
            )
            out_path = resolve_within(book_dir, filename)
            atomic_write_bytes(out_path, data)
            mime = "text/plain; charset=utf-8"
        elif norm_fmt == "md":
            from services.file_naming import build_standard_output_filename, resolve_stage_token

            parts = [f"# {doc_stem} ({target_lang})\n"]
            for p in pages:
                parts.append(f"## Page {p['page_number']}\n\n{(p.get('translated_text') or '').strip()}\n")
            data = "\n".join(parts).encode("utf-8")
            filename = build_standard_output_filename(
                doc_stem or clean_book_ctx,
                source_lang=str(bundle.get("source_lang") or "eng"),
                target_lang=target_lang,
                stage=resolve_stage_token(bundle),
                ext="md",
            )
            out_path = resolve_within(book_dir, filename)
            atomic_write_bytes(out_path, data)
            mime = "text/markdown; charset=utf-8"
        else:
            from services.file_naming import build_standard_output_filename, resolve_stage_token

            # PDF export: reuse verified input PDF or synthesize a reference PDF first
            src_pdf_str = bundle.get("input_pdf_path")
            src_pdf_path: Optional[Path] = None
            if src_pdf_str and Path(src_pdf_str).is_file():
                src_pdf_path = storage_manager.verify_path_ownership(src_pdf_str, context=ctx, require_job=False)
            else:
                synth_pages = [
                    {"page_number": int(p["page_number"]), "text": p.get("translated_text") or p.get("original_text") or ""}
                    for p in pages
                ]
                src_pdf_path = storage_manager.allocate_upload_path(f"{doc_stem}_ref.pdf", context=ctx)
                synthesize_reference_pdf_from_pages(synth_pages, src_pdf_path)

            export_pages_dict = {
                str(int(p["page_number"])): {
                    "page_number": int(p["page_number"]),
                    "translated_text": p.get("translated_text", ""),
                    "alignment": p.get("alignment", "left"),
                    "font_size": p.get("font_size", 11.5),
                    "line_spacing": p.get("line_spacing", 1.5),
                }
                for p in pages
            }
            filename = build_standard_output_filename(
                doc_stem or clean_book_ctx,
                source_lang=str(bundle.get("source_lang") or "eng"),
                target_lang=target_lang,
                stage=resolve_stage_token(bundle),
                ext="pdf",
            )
            out_path = resolve_within(book_dir, filename)
            run_pdf_export_job(
                source_pdf_path=str(src_pdf_path),
                output_pdf_path=str(out_path),
                checkpoint_data={"pages": export_pages_dict},
                target_lang=target_lang,
            )
            data = out_path.read_bytes()
            mime = "application/pdf"

        replaced_duplicates: List[str] = []
        if replace_latest and out_path.is_file():
            target_norm = _normalize_logical_book_stem(out_path.stem)
            target_ext = out_path.suffix.lower()
            scan_dirs = [book_dir] if book_dir == book_root_dir else [book_dir, book_root_dir]
            for s_dir in scan_dirs:
                if not s_dir.is_dir():
                    continue
                for cand in list(s_dir.iterdir()):
                    if not cand.is_file() or cand.resolve() == out_path.resolve():
                        continue
                    if cand.suffix.lower() == target_ext and _normalize_logical_book_stem(cand.stem) == target_norm:
                        try:
                            cand.unlink()
                            replaced_duplicates.append(cand.name)
                        except OSError as _dup_exc:
                            from services.runtime_incident_store import record_runtime_incident
                            record_runtime_incident(
                                "services.local_document_loader",
                                "save_editor_bundle_unlink_dup",
                                _dup_exc,
                                severity="debug",
                            )

        spaces_synced = False
        spaces_key = ""
        try:
            from services.runtime_secrets import get_runtime_secrets_service
            sp_client = get_runtime_secrets_service().get_spaces_client()
            if sp_client is not None and data:
                spaces_key = f"{ctx.tenant_id}/books/{clean_book_ctx}/{filename}"
                spaces_synced = bool(sp_client.upload_bytes(spaces_key, data, content_type=mime))
        except Exception:
            spaces_synced = False

        # Maintain strict Source -> Translated lineage when source_book_id is present
        src_book_id = str(bundle.get("source_book_id") or "").strip()
        if src_book_id:
            try:
                from services.book_lineage_store import get_book_lineage_store
                get_book_lineage_store().register_or_update_translation(
                    source_book_id=src_book_id,
                    tenant_id=ctx.tenant_id,
                    user_id=ctx.user_id,
                    target_lang=target_lang,
                    output_format=norm_fmt,
                    filename=filename,
                    stored_path=str(out_path),
                    status="proofread",
                    job_id=str(bundle.get("job_id") or ""),
                )
            except Exception:
                pass

        return {
            "book_context": clean_book_ctx,
            "export_format": norm_fmt,
            "filename": filename,
            "saved_path": str(out_path),
            "bytes": data,
            "mime": mime,
            "replaced_duplicates": replaced_duplicates,
            "spaces_synced": spaces_synced,
            "spaces_key": spaces_key if spaces_synced else "",
            "source_book_id": src_book_id,
        }


def convert_saved_book_file(
    file_path: Union[str, Path],
    output_format: str,
    *,
    ctx: TenantJobContext,
    storage_manager: StorageManager,
) -> Dict[str, Any]:
    """
    Converts any tenant-verified saved Book Library file (`.pdf`, `.docx`, `.pptx`, `.xlsx`,
    `.html`, `.txt`, `.md`, `.json`) on demand into `pdf`, `docx`, `xlsx`, `html`, `txt`, or `md`.
    Zero external office-library dependencies; keeps idle memory at 0 MB until clicked.
    """
    fmt = (output_format or "pdf").strip().lower()
    if fmt not in SUPPORTED_OUTPUT_FORMATS:
        raise ValueError(f"Unsupported output format '{fmt}'. Choose from {', '.join(SUPPORTED_OUTPUT_FORMATS)}.")

    raw_str = str(file_path or "")
    if ".." in Path(raw_str).parts:
        raise PathTraversalError("Path traversal ('..') is forbidden.")

    with tenant_job_scope(ctx):
        verified = storage_manager.verify_path_ownership(raw_str, context=ctx, require_job=False)
        if not verified.is_file():
            raise FileNotFoundError(f"File not found: {verified.name}")

        ext = verified.suffix.lower()
        doc_stem = sanitize_stem(verified.stem)
        source_pdf_path: Optional[str] = None
        target_lang = DEFAULT_TARGET_LANGUAGE
        pages: List[Dict[str, Any]] = []

        if ext == ".pdf":
            source_pdf_path = str(verified)
            loaded_from_sibling = False
            sibling_candidates: List[Path] = []
            try:
                with pymupdf.open(str(verified)) as _pdf_cnt_doc:
                    _std_sib = _saved_text_of_pdf(verified, len(_pdf_cnt_doc))
                if _std_sib is not None and _std_sib not in sibling_candidates:
                    sibling_candidates.insert(0, _std_sib)
            except Exception:
                pass
            if verified.stem.endswith("_seamless"):
                sibling_candidates.append(
                    verified.parent / f"{verified.stem[:-len('_seamless')]}_editable.json"
                )
            sibling_candidates.append(verified.parent / f"{verified.stem}_editable.json")
            for cand in sibling_candidates:
                if not cand.is_file():
                    continue
                try:
                    verified_cand = storage_manager.verify_path_ownership(
                        str(cand), context=ctx, require_job=False
                    )
                    if not verified_cand.is_file():
                        continue
                    payload = json.loads(verified_cand.read_text(encoding="utf-8"))
                    raw_sib_pages = payload.get("pages") if isinstance(payload, dict) else None
                    if isinstance(raw_sib_pages, list) and raw_sib_pages:
                        parsed_sib: List[Dict[str, Any]] = []
                        for idx_s, sp in enumerate(raw_sib_pages, start=1):
                            if not isinstance(sp, dict):
                                continue
                            tr_txt = str(sp.get("translated_text") or "").strip()
                            or_txt = str(sp.get("original_text") or "").strip()
                            if not tr_txt and not or_txt:
                                continue
                            parsed_sib.append({
                                "page_number": int(sp.get("page_number") or idx_s),
                                "original_text": or_txt or tr_txt,
                                "translated_text": tr_txt or or_txt,
                                "indent_em": float(sp.get("indent_em", 0.0) or 0.0),
                                "justify": bool(sp.get("justify", False)),
                                "width_pt": float(sp.get("width_pt", 595.0) or 595.0),
                                "height_pt": float(sp.get("height_pt", 842.0) or 842.0),
                            })
                        if parsed_sib:
                            pages = parsed_sib
                            sib_lang = str(payload.get("target_lang") or "").strip().lower()
                            if sib_lang in SUPPORTED_LANGUAGES:
                                target_lang = sib_lang
                            loaded_from_sibling = True
                            break
                except Exception as _sib_exc:
                    logger.warning(
                        "Sibling editable JSON fast path failed for %s: %s",
                        cand,
                        _sib_exc,
                    )
            if not loaded_from_sibling:
                raw_pdf_pages = extract_pdf_pages_structured(verified)
                for rp in raw_pdf_pages:
                    pages.append({
                        "page_number": rp["page_number"],
                        "original_text": rp["text"],
                        "translated_text": rp["text"],
                        "indent_em": rp.get("indent_em", 0.0),
                        "justify": rp.get("justify", False),
                        "width_pt": rp.get("width_pt", 595.0),
                        "height_pt": rp.get("height_pt", 842.0),
                    })
        elif ext in EDITABLE_LOCAL_EXTENSIONS:
            bundle = load_local_file_into_editor_bundle(verified, ctx=ctx, storage_manager=storage_manager)
            pages = bundle["pages"]
            target_lang = bundle.get("target_lang", DEFAULT_TARGET_LANGUAGE)
            raw_pdf_ref = bundle.get("input_pdf_path")
            if raw_pdf_ref:
                try:
                    verified_pdf = storage_manager.verify_path_ownership(
                        str(raw_pdf_ref), context=ctx, require_job=False
                    )
                    source_pdf_path = str(verified_pdf) if verified_pdf.is_file() else None
                except Exception:
                    source_pdf_path = None
        else:
            parsed = parse_document_to_pages(verified.read_bytes(), verified.name, prefer_docling=False)
            for idx, p in enumerate(parsed.get("pages") or [], start=1):
                txt = str(p.get("cleaned_text") or p.get("text") or "")
                pages.append({
                    "page_number": int(p.get("page_number", idx)),
                    "original_text": txt,
                    "translated_text": txt,
                })

        # Infer target language from parent folder name if it is a supported language code (e.g. books/<book>/hin/<file>)
        if verified.parent.name.lower() in SUPPORTED_LANGUAGES:
            target_lang = verified.parent.name.lower()
        elif pages:
            sample = "\n\n".join(str(p.get("translated_text") or "") for p in pages[:3]).strip()
            if sample:
                det = detect_language_from_text(sample)
                det_code = getattr(det, "language_code", None)
                if det_code in SUPPORTED_LANGUAGES:
                    target_lang = det_code

        return render_structured_document(
            pages,
            output_format=fmt,
            target_lang=target_lang,
            doc_stem=doc_stem,
            book_title=doc_stem.replace("_", " "),
            source_pdf_path=source_pdf_path,
        )


# ------------------------------------------------------------------
# Book Library Duplicate Detection & 1-Click Merge/Cleanup
# ------------------------------------------------------------------

_DUP_SUFFIX_RE = re.compile(
    r"(?:_edited|_final|_copy|_proofread|_v\d+|_\d{8}(?:_\d{6})?|\(\d+\))+$",
    re.IGNORECASE,
)


def _normalize_logical_book_stem(stem: str) -> str:
    from services.file_naming import ISO_LANG_MAP, parse_standard_filename

    parsed = parse_standard_filename(f"{stem}.pdf")
    if parsed.get("is_standard"):
        base_t = re.sub(r"[\s\-]+", "_", parsed["title_display"].strip().lower()).strip("_")
        tgt_iso = str(parsed.get("target_code") or "").lower()
        return f"{base_t}_{tgt_iso}".strip("_") or "book"

    clean = re.sub(r"[\s\-]+", "_", (stem or "").strip().lower())
    prev = None
    while prev != clean:
        prev = clean
        clean = _DUP_SUFFIX_RE.sub("", clean).strip("_")
    # Map trailing legacy 3-letter language suffix (e.g. `_hin`) to ISO tag (`_hi`) for cross-format dedup
    parts = clean.split("_")
    if len(parts) >= 2 and parts[-1] in ISO_LANG_MAP:
        parts[-1] = ISO_LANG_MAP[parts[-1]].lower()
        clean = "_".join(parts)
    return clean or "book"


_FILE_SHA256_CACHE: Dict[Tuple[str, int, int], str] = {}
_FILE_SHA256_CACHE_MAX = 4096


def _file_sha256(path: Path) -> str:
    import hashlib
    st = path.stat()
    cache_key = (str(path.resolve()), int(st.st_mtime_ns), int(st.st_size))
    cached = _FILE_SHA256_CACHE.get(cache_key)
    if cached is not None:
        return cached
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    digest = h.hexdigest()
    if len(_FILE_SHA256_CACHE) >= _FILE_SHA256_CACHE_MAX:
        _FILE_SHA256_CACHE.clear()
    _FILE_SHA256_CACHE[cache_key] = digest
    return digest


def detect_duplicate_books(grouped_books: Dict[str, List[Path]]) -> Dict[str, Any]:
    """
    Scans a tenant's Book Library for duplicate files using BOTH:
      1. Exact SHA-256 content match across the library (pre-filtered by file size & mtime-cached).
      2. Logical duplicate stem + extension within the same book folder (e.g., older timestamped/draft copies).
    Always keeps the newest file (latest mtime) in each group.
    """
    all_entries: List[Tuple[str, Path]] = []
    for book_name, files in (grouped_books or {}).items():
        for fp in files or []:
            p = Path(fp)
            if p.is_file():
                all_entries.append((book_name, p))

    by_logical: Dict[Tuple[str, str, str], List[Path]] = {}
    by_size: Dict[int, List[Path]] = {}
    for book_name, p in all_entries:
        lkey = (book_name.strip().lower(), _normalize_logical_book_stem(p.stem), p.suffix.lower())
        by_logical.setdefault(lkey, []).append(p)
        try:
            by_size.setdefault(int(p.stat().st_size), []).append(p)
        except OSError as _stat_exc:
            from services.runtime_incident_store import record_runtime_incident as _rec_inc
            _rec_inc("services.local_document_loader", "detect_duplicate_books_stat", _stat_exc, severity="debug")

    # Only SHA-256 hash files that share an exact byte size (unique sizes can never collide)
    by_hash: Dict[str, List[Path]] = {}
    for _fsize, size_paths in by_size.items():
        if len(size_paths) < 2:
            continue
        for p in size_paths:
            try:
                by_hash.setdefault(_file_sha256(p), []).append(p)
            except OSError as _sha_exc:
                from services.runtime_incident_store import record_runtime_incident as _rec_inc
                _rec_inc("services.local_document_loader", "detect_duplicate_books_sha256", _sha_exc, severity="debug")

    groups: List[Dict[str, Any]] = []
    marked_remove: set[Path] = set()

    def _register_group(reason: str, label: str, paths: List[Path]) -> None:
        uniq = sorted({p.resolve() for p in paths}, key=lambda x: (x.stat().st_mtime, x.name), reverse=True)
        if len(uniq) < 2:
            return
        keep = uniq[0]
        to_rem = [p for p in uniq[1:] if p not in marked_remove]
        if not to_rem:
            return
        for r in to_rem:
            marked_remove.add(r)
        groups.append({
            "reason": reason,
            "label": label,
            "keep": keep,
            "remove": to_rem,
            "freed_bytes": sum(r.stat().st_size for r in to_rem if r.is_file()),
        })

    for (bname, nstem, ext), plist in by_logical.items():
        if len(plist) >= 2:
            _register_group("Same book & format (older copy)", f"{bname}/{nstem}{ext}", plist)

    for digest, plist in by_hash.items():
        if len(plist) >= 2:
            _register_group("Exact identical file content", f"sha256:{digest[:10]}", plist)

    total_remove = sum(len(g["remove"]) for g in groups)
    total_freed = sum(int(g["freed_bytes"]) for g in groups)
    return {
        "has_duplicates": total_remove > 0,
        "duplicate_groups": groups,
        "duplicate_count": total_remove,
        "freed_bytes": total_freed,
    }


def deduplicate_book_library(
    grouped_books: Dict[str, List[Path]],
    *,
    ctx: TenantJobContext,
    storage_manager: StorageManager,
    soft_delete_fn: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Removes all older duplicate book files in a single click (keeping the newest copy in every group).
    Uses `soft_delete_fn` (7-day recoverable Trash) when provided, with strict tenant ownership verification.
    """
    scan = detect_duplicate_books(grouped_books)
    removed_names: List[str] = []
    freed_bytes = 0
    with tenant_job_scope(ctx):
        for grp in scan["duplicate_groups"]:
            for rem_p in grp["remove"]:
                verified = storage_manager.verify_path_ownership(rem_p, context=ctx, require_job=False)
                if not verified.is_file():
                    continue
                sz = verified.stat().st_size
                if soft_delete_fn is not None:
                    soft_delete_fn(verified, ctx=ctx, storage_manager=storage_manager)
                else:
                    verified.unlink()
                removed_names.append(verified.name)
                freed_bytes += sz
    return {
        "groups_cleaned": len(scan["duplicate_groups"]),
        "removed_count": len(removed_names),
        "removed_names": removed_names,
        "freed_bytes": freed_bytes,
    }


def _classify_book_file(path: Path, *, book_name: str, active_filenames: set[str]) -> Dict[str, Any]:
    """Classifies a saved Book Library file as `source` or `converted` with a human-readable status."""
    name_low = path.name.lower()
    stem_low = path.stem.lower()
    ext_low = path.suffix.lower()
    parent_low = path.parent.name.lower()

    is_source = (
        stem_low.endswith("_ref")
        or stem_low.startswith("source_")
        or stem_low.startswith("orig_")
        or parent_low in ("source", "uploads", "original")
    )

    if path.name in active_filenames:
        role = "converted"
        status_badge = "🔄 Converting"
    elif is_source:
        role = "source"
        status_badge = "📄 Source"
    elif any(tok in stem_low for tok in ("_edited", "_proofread", "_final")) or ext_low == ".epub":
        role = "converted"
        status_badge = "✅ Proofread / Final"
    elif ext_low == ".json":
        role = "converted"
        status_badge = "📝 Editable Draft"
    else:
        role = "converted"
        status_badge = "🔵 Converted"

    lang_hint = parent_low if parent_low in SUPPORTED_LANGUAGES else ""
    if not lang_hint:
        for code in SUPPORTED_LANGUAGES:
            if f"_{code}" in stem_low or stem_low.endswith(code):
                lang_hint = code
                break

    size_kb = round(path.stat().st_size / 1024.0, 1) if path.is_file() else 0.0
    return {
        "path": path,
        "name": path.name,
        "rel_label": f"{path.parent.name}/{path.name}" if path.parent.name != book_name else path.name,
        "role": role,
        "status": status_badge,
        "language": lang_hint or "—",
        "format": ext_low.lstrip(".").upper() or "FILE",
        "size_kb": size_kb,
    }


def build_book_library_tree(
    grouped_books: Dict[str, List[Path]],
    *,
    active_jobs: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Builds a structured tree model for Book Library:
      Book Folder -> [Source Documents] + [Converted / Proofread Documents] with live status badges.
    """
    active_names = {
        str(j.get("original_filename") or "").strip()
        for j in (active_jobs or [])
        if str(j.get("status") or "").lower() in ("queued", "running", "pausing", "paused", "resuming")
    }
    tree_nodes: List[Dict[str, Any]] = []
    tot_sources = 0
    tot_converted = 0
    tot_proofread = 0

    for book_name, files in (grouped_books or {}).items():
        sources: List[Dict[str, Any]] = []
        converted: List[Dict[str, Any]] = []
        for fp in files or []:
            p = Path(fp)
            if not p.is_file():
                continue
            item = _classify_book_file(p, book_name=book_name, active_filenames=active_names)
            if item["role"] == "source":
                sources.append(item)
                tot_sources += 1
            else:
                converted.append(item)
                tot_converted += 1
                if "Proofread" in item["status"]:
                    tot_proofread += 1

        if any("Converting" in c["status"] for c in converted):
            book_status = "🔄 Converting"
        elif any("Proofread" in c["status"] for c in converted):
            book_status = "✅ Proofread & Ready"
        elif converted:
            book_status = "🔵 Converted"
        else:
            book_status = "📄 Source Only"

        book_node = {
            "book_name": book_name,
            "status": book_status,
            "sources": sources,
            "converted": converted,
            "total_files": len(sources) + len(converted),
        }
        book_node["pipeline_gate"] = compute_book_next_action(book_node)
        tree_nodes.append(book_node)

    return {
        "books": tree_nodes,
        "summary": {
            "total_books": len(tree_nodes),
            "source_files": tot_sources,
            "converted_files": tot_converted,
            "proofread_files": tot_proofread,
        },
    }


def compute_book_next_action(book_node: Dict[str, Any]) -> Dict[str, Any]:
    """
    Determines the guided pipeline step, Next Action button, and strict download gate
    for a book in Book Library.
    Download is strictly locked (`allow_download=False`) until proofreading/finalization is complete.
    """
    status = str(book_node.get("status") or "")
    converted = book_node.get("converted") or []

    if "Converting" in status:
        return {
            "stage_index": 2,
            "stage_label": "Step 2/4: Converting in Progress",
            "next_action_label": "🔄 Next Action: View Live Progress",
            "next_action_type": "wait_converting",
            "allow_download": False,
            "guide_text": "Translation is running. Wait for conversion to finish before proofreading.",
        }
    if not converted or "Source Only" in status:
        return {
            "stage_index": 1,
            "stage_label": "Step 1/4: Needs Translation",
            "next_action_label": "➡️ Next Action: Translate This Book",
            "next_action_type": "translate",
            "allow_download": False,
            "guide_text": "Source book is saved. Click Next Action to translate it first.",
        }
    if "Proofread" in status:
        return {
            "stage_index": 4,
            "stage_label": "Step 4/4: Complete — Ready to Download",
            "next_action_label": "",
            "next_action_type": "ready",
            "allow_download": True,
            "guide_text": "All pipeline steps are complete. You can now prepare and download your final book.",
        }
    return {
        "stage_index": 3,
        "stage_label": "Step 3/4: Needs Proofreading & Finalize",
        "next_action_label": "➡️ Next Action: Proofread & Finalize",
        "next_action_type": "proofread",
        "allow_download": False,
        "guide_text": "Translation finished. Complete 1-click proofreading & formatting to unlock Download.",
    }
