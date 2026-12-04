#!/usr/bin/env python3
"""
scripts/validate_pdf_preservation.py
------------------------------------
Phase 19: Automated PDF Layout, Image & Formula Preservation Validator.

Compares a source PDF and translated output PDF for:
1. Exact page count (`output_pages == input_pages`) and page dimensions (<= 1.0 pt).
2. Embedded image count & bounding-box coordinates (tolerance <= 4.0 pt).
3. Preserved formula regions and ZERO text-over-image / text-over-formula overlap.

Usage:
    ./venv/bin/python scripts/validate_pdf_preservation.py source.pdf output.pdf
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import pymupdf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from exporters.layout_math import compute_rect_intersection_area
from ocr.hybrid_page_router import HybridPageRouter


def _sorted_image_bboxes(page: pymupdf.Page) -> List[List[float]]:
    boxes: List[List[float]] = []
    for info in page.get_image_info(xrefs=True):
        bb = info.get("bbox")
        if bb and len(bb) == 4:
            boxes.append([round(float(v), 2) for v in bb])
    boxes.sort(key=lambda b: (b[1], b[0], b[3], b[2]))
    return boxes


def validate_pdf_preservation(
    source_pdf_path: str | Path,
    output_pdf_path: str | Path,
    *,
    bbox_tolerance_pt: float = 4.0,
) -> Dict[str, Any]:
    """Validates exact page count, page dimensions, image positions, and formula/image non-overlap."""
    src_doc = pymupdf.open(str(source_pdf_path))
    out_doc = pymupdf.open(str(output_pdf_path))
    issues: List[str] = []

    try:
        src_pages = len(src_doc)
        out_pages = len(out_doc)
        if src_pages != out_pages:
            issues.append(f"Page count mismatch: source={src_pages}, output={out_pages}")

        router = HybridPageRouter()
        src_routed = router.route_pdf(source_pdf_path)
        out_routed = router.route_pdf(output_pdf_path)

        total_src_images = 0
        total_out_images = 0
        total_src_formulas = 0
        total_overlap_collisions = 0

        for idx in range(min(src_pages, out_pages)):
            sp = src_doc[idx]
            op = out_doc[idx]
            p_num = idx + 1

            if abs(float(sp.rect.width) - float(op.rect.width)) > 1.0 or abs(
                float(sp.rect.height) - float(op.rect.height)
            ) > 1.0:
                issues.append(
                    f"Page {p_num} dimension mismatch: "
                    f"source=({sp.rect.width:.1f}x{sp.rect.height:.1f}), "
                    f"output=({op.rect.width:.1f}x{op.rect.height:.1f})"
                )

            s_imgs = _sorted_image_bboxes(sp)
            o_imgs = _sorted_image_bboxes(op)
            total_src_images += len(s_imgs)
            total_out_images += len(o_imgs)
            if len(s_imgs) != len(o_imgs):
                issues.append(f"Page {p_num} image count mismatch: source={len(s_imgs)}, output={len(o_imgs)}")
            else:
                for img_i, (sb, ob) in enumerate(zip(s_imgs, o_imgs)):
                    max_delta = max(abs(a - b) for a, b in zip(sb, ob))
                    if max_delta > bbox_tolerance_pt:
                        issues.append(
                            f"Page {p_num} image #{img_i} shifted by {max_delta:.2f}pt (limit {bbox_tolerance_pt}pt)"
                        )

            # Check protected formula & image obstacles from source against output non-formula text regions
            src_obstacles = [
                g for g in src_routed["pages"][idx].get("graphics", [])
                if g.get("kind") in ("image", "formula")
            ]
            src_formulas = [g for g in src_obstacles if g.get("kind") == "formula"]
            total_src_formulas += len(src_formulas)

            for reg in out_routed["pages"][idx].get("text_regions", []):
                rb = reg["bbox"]
                for obs in src_obstacles:
                    if compute_rect_intersection_area(rb, obs["bbox"]) > 1.0:
                        total_overlap_collisions += 1
                        issues.append(
                            f"Page {p_num} output text {rb} overlaps protected {obs['kind']} {obs['bbox']}"
                        )

        return {
            "passed": len(issues) == 0,
            "source_pages": src_pages,
            "output_pages": out_pages,
            "source_images": total_src_images,
            "output_images": total_out_images,
            "source_formulas": total_src_formulas,
            "overlap_collisions": total_overlap_collisions,
            "issues": issues,
        }
    finally:
        src_doc.close()
        out_doc.close()


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate PDF page, image, and formula preservation.")
    parser.add_argument("source_pdf", help="Path to source PDF")
    parser.add_argument("output_pdf", help="Path to translated output PDF")
    parser.add_argument("--tolerance", type=float, default=4.0, help="Bbox tolerance in pt (default: 4.0)")
    args = parser.parse_args(argv)

    report = validate_pdf_preservation(args.source_pdf, args.output_pdf, bbox_tolerance_pt=args.tolerance)
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
