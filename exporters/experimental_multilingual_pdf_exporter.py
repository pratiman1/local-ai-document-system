"""
exporters/experimental_multilingual_pdf_exporter.py
---------------------------------------------------
Phase 4B.2 Isolated Experimental Multilingual PDF Export Integration Prototype.

PURPOSE:
- Evaluates integrating the verified Phase 4B.1 HarfBuzz shaping utilities
  (`exporters/indic_pdf_shaping.py`, reused unmodified) with `pymupdf.Story` +
  `pymupdf.DocumentWriter` and selective transparent redaction + `show_pdf_page()`
  overlay onto an original PDF.
- Completely isolated from production export paths (`pdf_reconstructor.py`,
  `reportlab_pdf_exporter.py`, `PDFExportWorkerThread`, and UI panels).

DESIGN:
1. Pass 1 (HarfBuzz Overlay): Streams translated regions into a temporary
   multi-page overlay PDF via `pymupdf.Story` + `pymupdf.DocumentWriter`, sharing
   embedded Noto/Nimbus font xrefs across all pages.
2. Pass 2 (Selective Redaction + Overlay): Redacts ONLY explicitly selected
   translatable text regions (`fill=None`, `images=PDF_REDACT_IMAGE_NONE`,
   `graphics=False`), preserving images, vector graphics, table borders, and
   non-translatable headers/footers/page numbers, then stamps each overlay page
   via `page.show_pdf_page(page.rect, overlay_doc, idx, overlay=True)`.
3. Strict Safety & Telemetry: Detects image collisions, vertical inter-block
   collisions, font shrink, and overflow/clipping without silently dropping or
   overwriting protected content. Never injects speculative `/ActualText`.
"""

from __future__ import annotations

import gc
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import pymupdf

from exporters.indic_pdf_shaping import (
    build_shaped_css,
    build_shaped_html,
    get_script_font_config,
    normalize_indic_text,
)


@dataclass
class TranslatableRegion:
    """Explicitly bounded region on a source PDF page for experimental overlay."""

    region_id: str
    bbox: Tuple[float, float, float, float]  # (x0, y0, x1, y1) top-left origin
    translated_text: str = ""
    lang_code: Optional[str] = None
    region_type: str = "paragraph"  # paragraph, heading, table_cell, bullet_item, side_box, caption, header, footer, page_number
    is_translatable: bool = True
    font_size: float = 11.0
    min_font_size: float = 7.0
    line_height: Optional[float] = None
    bold: bool = False
    align: str = "left"
    color: str = "#1e293b"
    allow_expand: Optional[bool] = None
    cell_padding: Optional[float] = None

    @classmethod
    def from_obj(cls, obj: Union["TranslatableRegion", Dict[str, Any]], idx: int = 0) -> "TranslatableRegion":
        if isinstance(obj, cls):
            return obj
        bbox_raw = obj.get("bbox", (0.0, 0.0, 0.0, 0.0))
        bbox = (float(bbox_raw[0]), float(bbox_raw[1]), float(bbox_raw[2]), float(bbox_raw[3]))
        return cls(
            region_id=str(obj.get("region_id", f"r_{idx}")),
            bbox=bbox,
            translated_text=str(obj.get("translated_text", "")),
            lang_code=obj.get("lang_code"),
            region_type=str(obj.get("region_type", "paragraph")),
            is_translatable=bool(obj.get("is_translatable", True)),
            font_size=float(obj.get("font_size", 11.0)),
            min_font_size=float(obj.get("min_font_size", 7.0)),
            line_height=obj.get("line_height"),
            bold=bool(obj.get("bold", False)),
            align=str(obj.get("align", "left")),
            color=str(obj.get("color", "#1e293b")),
            allow_expand=obj.get("allow_expand"),
            cell_padding=obj.get("cell_padding"),
        )


@dataclass
class RegionRenderReport:
    """Telemetry for a single region processed on a page."""

    region_id: str
    region_type: str
    is_translatable: bool
    original_bbox: Tuple[float, float, float, float]
    placed_bbox: Tuple[float, float, float, float]
    filled_bbox: Optional[Tuple[float, float, float, float]]
    original_font_size: float
    final_font_size: float
    overflow: bool = False
    clipped: bool = False
    expanded: bool = False
    skipped_image_collision: bool = False
    warnings: List[str] = field(default_factory=list)


@dataclass
class PageExportReport:
    """Telemetry for a single reconstructed page."""

    page_number: int
    width: float
    height: float
    redacted_regions: int
    rendered_regions: int
    protected_regions: int
    image_count_before: int
    image_count_after: int
    drawing_count_before: int
    drawing_count_after: int
    overflow_count: int
    image_collision_skips: int
    region_reports: List[RegionRenderReport] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


@dataclass
class ExperimentalExportReport:
    """Aggregate report returned by `ExperimentalMultilingualPDFExporter.export_document`."""

    source_path: str
    output_path: str
    api_used: str
    page_count: int
    total_regions_redacted: int
    total_regions_rendered: int
    total_protected_regions: int
    total_overflow_regions: int
    total_image_collision_skips: int
    fonts_embedded: List[str]
    unique_font_xrefs: int
    total_page_font_refs: int
    font_reused: bool
    elapsed_seconds: float
    output_bytes: int
    temp_dir_cleaned: bool
    page_reports: List[PageExportReport] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def _rects_intersect_meaningfully(a: pymupdf.Rect, b: pymupdf.Rect, tol: float = 0.5) -> bool:
    inter = a & b
    if inter.is_empty:
        return False
    return inter.width > tol and inter.height > tol


def _horiz_overlap(a: pymupdf.Rect, b: pymupdf.Rect, tol: float = 2.0) -> bool:
    return not (a.x1 <= b.x0 + tol or a.x0 >= b.x1 - tol)


def _clamp_rect(rect: pymupdf.Rect, page_rect: pymupdf.Rect) -> pymupdf.Rect:
    x0 = max(page_rect.x0, min(rect.x0, page_rect.x1))
    y0 = max(page_rect.y0, min(rect.y0, page_rect.y1))
    x1 = max(x0, min(rect.x1, page_rect.x1))
    y1 = max(y0, min(rect.y1, page_rect.y1))
    return pymupdf.Rect(x0, y0, x1, y1)


def detect_table_cell_rects(
    page: pymupdf.Page,
    *,
    min_cell_width: float = 6.0,
    min_cell_height: float = 6.0,
) -> List[List[Tuple[float, float, float, float]]]:
    """
    Uses PyMuPDF's built-in `page.find_tables()` to discover vector-bordered table
    cell rectangles, filtering out degenerate stroke-width sliver cells (< 6pt).
    Returns a list of tables, each a list of cell `(x0, y0, x1, y1)` tuples.
    """
    tables_out: List[List[Tuple[float, float, float, float]]] = []
    if not hasattr(page, "find_tables"):
        return tables_out
    finder = page.find_tables()
    for tbl in getattr(finder, "tables", []) or []:
        cells = []
        for c in getattr(tbl, "cells", []) or []:
            if c is not None and len(c) == 4:
                x0, y0, x1, y1 = float(c[0]), float(c[1]), float(c[2]), float(c[3])
                if (x1 - x0) >= min_cell_width and (y1 - y0) >= min_cell_height:
                    cells.append((x0, y0, x1, y1))
        if cells:
            tables_out.append(cells)
    return tables_out


class ExperimentalMultilingualPDFExporter:
    """
    Isolated experimental multilingual PDF exporter combining:
    - Phase 4B.1 `indic_pdf_shaping` normalization, HTML escaping, and MuPDF built-in font config
    - `pymupdf.Story` + `pymupdf.DocumentWriter` HarfBuzz overlay generation
    - Selective transparent redaction + `show_pdf_page()` merge onto the source PDF
    """

    def __init__(
        self,
        source_pdf_path: Union[str, Path],
        *,
        target_lang: str = "hin",
        garbage: int = 3,
        bottom_margin: float = 18.0,
    ):
        self.source_pdf_path = Path(source_pdf_path).resolve()
        if not self.source_pdf_path.is_file():
            raise FileNotFoundError(f"Source PDF not found: {self.source_pdf_path}")
        self.target_lang = target_lang or "hin"
        self.garbage = int(garbage)
        self.bottom_margin = float(bottom_margin)

    def _fit_story_into_rect(
        self,
        *,
        html: str,
        cfg,
        rect: pymupdf.Rect,
        start_fs: float,
        min_fs: float,
        line_height: Optional[float],
        color: str,
        align: str,
        bold: bool,
    ) -> Tuple[pymupdf.Story, float, bool, pymupdf.Rect]:
        """
        Finds the largest font size in `[min_fs, start_fs]` (step 0.5 pt) that fits `html`
        inside `rect` using `pymupdf.Story.place()`. Returns `(story, used_fs, overflow, filled)`.
        """
        effective_min = max(5.0, min(min_fs, start_fs))
        cur_fs = float(start_fs)
        last_story: Optional[pymupdf.Story] = None
        last_filled = pymupdf.Rect(rect)

        while True:
            css = build_shaped_css(
                cfg,
                font_size=cur_fs,
                line_height=line_height,
                color=color,
                align=align,
                bold=bold,
            )
            story = pymupdf.Story(html=html, user_css=css)
            more, filled = story.place(rect)
            last_story = story
            last_filled = pymupdf.Rect(filled)
            if not more:
                return story, round(cur_fs, 2), False, last_filled
            if cur_fs <= effective_min + 1e-6:
                return last_story, round(cur_fs, 2), True, last_filled
            cur_fs = max(effective_min, round(cur_fs - 0.5, 2))

    def _collect_image_rects(self, page: pymupdf.Page) -> List[pymupdf.Rect]:
        rects: List[pymupdf.Rect] = []
        seen_xrefs = set()
        for img_info in page.get_images(full=True):
            xref = img_info[0]
            if xref in seen_xrefs:
                continue
            seen_xrefs.add(xref)
            try:
                for r in page.get_image_rects(xref):
                    if not r.is_empty and r.width > 1.0 and r.height > 1.0:
                        rects.append(pymupdf.Rect(r))
            except Exception as _sup_exc:
                from services.runtime_incident_store import record_runtime_incident as _rec_inc
                _rec_inc("exporters.experimental_multilingual_pdf_exporter", "line_275", _sup_exc, severity="debug")
        return rects

    def export_document(
        self,
        pages_regions: Dict[int, Sequence[Union[TranslatableRegion, Dict[str, Any]]]],
        output_pdf_path: Union[str, Path],
        *,
        page_range: Optional[Sequence[int]] = None,
    ) -> ExperimentalExportReport:
        """
        Reconstructs selected/all pages from `self.source_pdf_path` into `output_pdf_path`:
        - Preserves exact page count, order, and per-page dimensions (A4 portrait/landscape, Letter, mixed).
        - Redacts ONLY explicitly translatable regions that will be rendered.
        - Preserves images, vector drawings, table borders, headers, footers, and page numbers.
        - Overlays HarfBuzz-shaped multilingual text rendered via `Story` + `DocumentWriter`.
        """
        t0 = time.perf_counter()
        out_path = Path(output_pdf_path).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = out_path.with_suffix(".tmp.pdf")

        src_doc = pymupdf.open(str(self.source_pdf_path))
        total_src_pages = len(src_doc)
        if page_range is not None:
            target_pages = [int(p) for p in page_range]
            for p in target_pages:
                if p < 1 or p > total_src_pages:
                    src_doc.close()
                    raise ValueError(f"Requested page {p} out of range 1..{total_src_pages}.")
        else:
            target_pages = list(range(1, total_src_pages + 1))

        page_reports: List[PageExportReport] = []
        all_warnings: List[str] = []
        redactions_by_overlay_idx: List[List[Tuple[pymupdf.Rect, str]]] = []
        temp_dir_path: Optional[Path] = None

        try:
            with tempfile.TemporaryDirectory(prefix="exp_pdf_overlay_") as tmp_dir:
                temp_dir_path = Path(tmp_dir)
                overlay_pdf_path = temp_dir_path / "overlay_story.pdf"

                # =============================================================
                # PASS 1: Render multi-page transparent overlay via Story + DocumentWriter
                # =============================================================
                writer = pymupdf.DocumentWriter(str(overlay_pdf_path))
                try:
                    for ov_idx, p_num in enumerate(target_pages):
                        src_page = src_doc[p_num - 1]
                        p_rect = pymupdf.Rect(src_page.rect)
                        image_rects = self._collect_image_rects(src_page)
                        img_before = len(src_page.get_images(full=True))
                        draw_before = len(src_page.get_drawings())

                        raw_regs = pages_regions.get(p_num) or pages_regions.get(str(p_num)) or []  # type: ignore[arg-type]
                        regions = [TranslatableRegion.from_obj(r, idx=i) for i, r in enumerate(raw_regs)]

                        protected_rects: List[pymupdf.Rect] = []
                        translatable_regions: List[TranslatableRegion] = []
                        p_reg_reports: List[RegionRenderReport] = []
                        p_warnings: List[str] = []

                        for r in regions:
                            r_rect = _clamp_rect(pymupdf.Rect(r.bbox), p_rect)
                            if not r.is_translatable or r.region_type in ("header", "footer", "page_number"):
                                protected_rects.append(r_rect)
                                p_reg_reports.append(
                                    RegionRenderReport(
                                        region_id=r.region_id,
                                        region_type=r.region_type,
                                        is_translatable=False,
                                        original_bbox=r.bbox,
                                        placed_bbox=tuple(round(v, 2) for v in r_rect),  # type: ignore[arg-type]
                                        filled_bbox=None,
                                        original_font_size=r.font_size,
                                        final_font_size=r.font_size,
                                    )
                                )
                            else:
                                translatable_regions.append(r)

                        # Deterministic top-to-bottom, left-to-right placement order
                        translatable_regions.sort(key=lambda r: (round(r.bbox[1], 1), round(r.bbox[0], 1)))

                        dev = writer.begin_page(p_rect)
                        placed_non_table_rects: List[pymupdf.Rect] = []
                        page_redactions: List[Tuple[pymupdf.Rect, str]] = []
                        rendered_count = 0
                        overflow_count = 0
                        img_collision_skips = 0

                        for r_idx, reg in enumerate(translatable_regions):
                            orig_rect = _clamp_rect(pymupdf.Rect(reg.bbox), p_rect)
                            is_cell = (reg.region_type == "table_cell")
                            pad = reg.cell_padding if reg.cell_padding is not None else (2.0 if is_cell else 0.0)
                            work_rect = pymupdf.Rect(
                                orig_rect.x0 + pad,
                                orig_rect.y0 + pad,
                                max(orig_rect.x0 + pad + 4.0, orig_rect.x1 - pad),
                                max(orig_rect.y0 + pad + 4.0, orig_rect.y1 - pad),
                            )
                            work_rect = _clamp_rect(work_rect, p_rect)

                            reg_warnings: List[str] = []

                            # 1. Image collision safety check
                            collides_img = any(
                                _rects_intersect_meaningfully(work_rect, ir)
                                for ir in image_rects
                            )
                            if collides_img:
                                msg = (
                                    f"Page {p_num} region '{reg.region_id}' overlaps an embedded image "
                                    f"{tuple(round(v, 1) for v in work_rect)}; skipped to protect image."
                                )
                                reg_warnings.append(msg)
                                p_warnings.append(msg)
                                img_collision_skips += 1
                                p_reg_reports.append(
                                    RegionRenderReport(
                                        region_id=reg.region_id,
                                        region_type=reg.region_type,
                                        is_translatable=True,
                                        original_bbox=reg.bbox,
                                        placed_bbox=tuple(round(v, 2) for v in work_rect),  # type: ignore[arg-type]
                                        filled_bbox=None,
                                        original_font_size=reg.font_size,
                                        final_font_size=reg.font_size,
                                        skipped_image_collision=True,
                                        warnings=reg_warnings,
                                    )
                                )
                                continue

                            # 2. Vertical collision prevention with previously placed non-table blocks
                            if not is_cell:
                                for prev_r in placed_non_table_rects:
                                    if _horiz_overlap(work_rect, prev_r) and work_rect.y0 < prev_r.y1 + 2.0:
                                        shift = (prev_r.y1 + 2.0) - work_rect.y0
                                        work_rect = pymupdf.Rect(
                                            work_rect.x0,
                                            work_rect.y0 + shift,
                                            work_rect.x1,
                                            min(p_rect.y1 - self.bottom_margin, max(work_rect.y1, work_rect.y0 + shift + 12.0)),
                                        )

                            # 3. Compute safe downward expansion limit (strictly disabled for table cells)
                            allow_expand = (
                                bool(reg.allow_expand)
                                if reg.allow_expand is not None
                                else (not is_cell)
                            )
                            max_safe_y1 = work_rect.y1
                            if allow_expand:
                                ceiling = p_rect.y1 - self.bottom_margin
                                # Do not expand into protected headers/footers or images below
                                for ex_r in protected_rects + image_rects:
                                    if _horiz_overlap(work_rect, ex_r) and ex_r.y0 > work_rect.y0:
                                        ceiling = min(ceiling, ex_r.y0 - 2.0)
                                # Do not expand into the next translatable region in the same column band
                                for next_reg in translatable_regions[r_idx + 1:]:
                                    next_r = pymupdf.Rect(next_reg.bbox)
                                    if _horiz_overlap(work_rect, next_r) and next_r.y0 > work_rect.y0:
                                        ceiling = min(ceiling, next_r.y0 - 2.0)
                                max_safe_y1 = max(work_rect.y1, ceiling)

                            # 4. Prepare normalized, escaped HTML & fit via MuPDF Story
                            norm_text = normalize_indic_text(reg.translated_text)
                            cfg = get_script_font_config(reg.lang_code or self.target_lang)
                            html = build_shaped_html(norm_text, cfg, paragraphs=not is_cell)

                            if not norm_text.strip():
                                # Explicitly redact empty translatable region if requested, without drawing
                                page_redactions.append((orig_rect, reg.region_type))
                                p_reg_reports.append(
                                    RegionRenderReport(
                                        region_id=reg.region_id,
                                        region_type=reg.region_type,
                                        is_translatable=True,
                                        original_bbox=reg.bbox,
                                        placed_bbox=tuple(round(v, 2) for v in work_rect),  # type: ignore[arg-type]
                                        filled_bbox=None,
                                        original_font_size=reg.font_size,
                                        final_font_size=reg.font_size,
                                    )
                                )
                                continue

                            story, used_fs, overflow, filled = self._fit_story_into_rect(
                                html=html,
                                cfg=cfg,
                                rect=work_rect,
                                start_fs=reg.font_size,
                                min_fs=reg.min_font_size,
                                line_height=reg.line_height,
                                color=reg.color,
                                align=reg.align,
                                bold=reg.bold,
                            )

                            expanded = False
                            final_rect = work_rect
                            if overflow and allow_expand and max_safe_y1 > work_rect.y1 + 1.0:
                                exp_rect = pymupdf.Rect(work_rect.x0, work_rect.y0, work_rect.x1, max_safe_y1)
                                story, used_fs, overflow, filled = self._fit_story_into_rect(
                                    html=html,
                                    cfg=cfg,
                                    rect=exp_rect,
                                    start_fs=reg.font_size,
                                    min_fs=reg.min_font_size,
                                    line_height=reg.line_height,
                                    color=reg.color,
                                    align=reg.align,
                                    bold=reg.bold,
                                )
                                final_rect = exp_rect
                                expanded = True

                            # Draw fitted Story onto DocumentWriter device
                            story.draw(dev)
                            rendered_count += 1
                            page_redactions.append((orig_rect, reg.region_type))

                            if not is_cell:
                                placed_non_table_rects.append(
                                    pymupdf.Rect(
                                        final_rect.x0,
                                        final_rect.y0,
                                        final_rect.x1,
                                        max(filled.y1, final_rect.y0 + 1.0),
                                    )
                                )

                            clipped = overflow
                            if overflow:
                                overflow_count += 1
                                msg = (
                                    f"Page {p_num} region '{reg.region_id}' ({reg.region_type}) overflowed/clipped "
                                    f"box {tuple(round(v, 1) for v in final_rect)} at {used_fs}pt."
                                )
                                reg_warnings.append(msg)
                                p_warnings.append(msg)

                            p_reg_reports.append(
                                RegionRenderReport(
                                    region_id=reg.region_id,
                                    region_type=reg.region_type,
                                    is_translatable=True,
                                    original_bbox=reg.bbox,
                                    placed_bbox=tuple(round(v, 2) for v in final_rect),  # type: ignore[arg-type]
                                    filled_bbox=tuple(round(v, 2) for v in filled),  # type: ignore[arg-type]
                                    original_font_size=reg.font_size,
                                    final_font_size=used_fs,
                                    overflow=overflow,
                                    clipped=clipped,
                                    expanded=expanded,
                                    warnings=reg_warnings,
                                )
                            )

                        writer.end_page()
                        redactions_by_overlay_idx.append(page_redactions)
                        all_warnings.extend(p_warnings)
                        page_reports.append(
                            PageExportReport(
                                page_number=p_num,
                                width=round(float(p_rect.width), 2),
                                height=round(float(p_rect.height), 2),
                                redacted_regions=len(page_redactions),
                                rendered_regions=rendered_count,
                                protected_regions=len(protected_rects),
                                image_count_before=img_before,
                                image_count_after=img_before,
                                drawing_count_before=draw_before,
                                drawing_count_after=draw_before,
                                overflow_count=overflow_count,
                                image_collision_skips=img_collision_skips,
                                region_reports=p_reg_reports,
                                warnings=p_warnings,
                            )
                        )
                    writer.close()
                except Exception:
                    try:
                        writer.close()
                    except Exception as _sup_exc:
                        from services.runtime_incident_store import record_runtime_incident as _rec_inc
                        _rec_inc("exporters.experimental_multilingual_pdf_exporter", "line_562", _sup_exc, severity="debug")
                    raise

                # =============================================================
                # PASS 2: Selective transparent redaction + overlay merge via show_pdf_page
                # =============================================================
                overlay_doc = pymupdf.open(str(overlay_pdf_path))
                if page_range is not None and len(target_pages) < total_src_pages:
                    work_doc = pymupdf.open()
                    for p_num in target_pages:
                        work_doc.insert_pdf(src_doc, from_page=p_num - 1, to_page=p_num - 1)
                    src_doc.close()
                    src_doc = None  # type: ignore[assignment]
                else:
                    work_doc = src_doc
                    src_doc = None  # type: ignore[assignment]

                try:
                    for ov_idx, p_rep in enumerate(page_reports):
                        page = work_doc[ov_idx]
                        page_reds = redactions_by_overlay_idx[ov_idx]
                        if page_reds:
                            for r_rect, r_type in page_reds:
                                # Inset table cell redaction slightly so border strokes at cell edges stay untouched
                                if r_type == "table_cell" and r_rect.width > 6.0 and r_rect.height > 6.0:
                                    redact_r = pymupdf.Rect(
                                        r_rect.x0 + 0.75,
                                        r_rect.y0 + 0.75,
                                        r_rect.x1 - 0.75,
                                        r_rect.y1 - 0.75,
                                    )
                                else:
                                    redact_r = r_rect
                                page.add_redact_annot(redact_r, fill=None)
                            page.apply_redactions(
                                images=pymupdf.PDF_REDACT_IMAGE_NONE,
                                graphics=False,
                            )

                        # Stamp transparent HarfBuzz overlay page matching exact geometry
                        page.show_pdf_page(page.rect, overlay_doc, ov_idx, overlay=True)

                        p_rep.image_count_after = len(page.get_images(full=True))
                        p_rep.drawing_count_after = len(page.get_drawings())

                        if (ov_idx + 1) % 25 == 0:
                            gc.collect()

                    work_doc.save(
                        str(tmp_out),
                        garbage=self.garbage,
                        deflate=True,
                    )
                finally:
                    overlay_doc.close()
                    work_doc.close()

            tmp_out.replace(out_path)
        except Exception:
            if src_doc is not None:
                try:
                    src_doc.close()
                except Exception as _sup_exc:
                    from services.runtime_incident_store import record_runtime_incident as _rec_inc
                    _rec_inc("exporters.experimental_multilingual_pdf_exporter", "line_625", _sup_exc, severity="debug")
            if tmp_out.exists():
                tmp_out.unlink()
            raise

        elapsed = time.perf_counter() - t0
        temp_cleaned = (temp_dir_path is not None and not temp_dir_path.exists())

        # =====================================================================
        # PASS 3: Verify output page count and font resource reuse
        # =====================================================================
        unique_xrefs = set()
        font_names = set()
        total_refs = 0
        verify_doc = pymupdf.open(str(out_path))
        try:
            out_page_count = len(verify_doc)
            for pg in verify_doc:
                for f in pg.get_fonts(full=True):
                    unique_xrefs.add(f[0])
                    if len(f) > 3 and f[3]:
                        font_names.add(f[3])
                    total_refs += 1
        finally:
            verify_doc.close()

        font_reused = (out_page_count > 1 and total_refs > 0 and len(unique_xrefs) < total_refs)

        return ExperimentalExportReport(
            source_path=str(self.source_pdf_path),
            output_path=str(out_path),
            api_used="pymupdf.Story+DocumentWriter+show_pdf_page",
            page_count=out_page_count,
            total_regions_redacted=sum(p.redacted_regions for p in page_reports),
            total_regions_rendered=sum(p.rendered_regions for p in page_reports),
            total_protected_regions=sum(p.protected_regions for p in page_reports),
            total_overflow_regions=sum(p.overflow_count for p in page_reports),
            total_image_collision_skips=sum(p.image_collision_skips for p in page_reports),
            fonts_embedded=sorted(font_names),
            unique_font_xrefs=len(unique_xrefs),
            total_page_font_refs=total_refs,
            font_reused=font_reused,
            elapsed_seconds=round(elapsed, 4),
            output_bytes=out_path.stat().st_size,
            temp_dir_cleaned=temp_cleaned,
            page_reports=page_reports,
            warnings=all_warnings,
        )
