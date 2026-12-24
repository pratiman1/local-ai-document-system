"""
extractors/hidden_text.py
-------------------------
Text that a page holds but does not show. Some books hide the running header of a chapter's first page under a
white box. Translated and drawn again, it would suddenly be visible.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import pymupdf


def _is_covered(box: Tuple[float, ...], order: int, covers: List[Tuple[int, pymupdf.Rect]]) -> bool:
    x, y = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
    return any(
        painted > order and cover.x0 <= box[0] + 1.0 and cover.x1 >= box[2] - 1.0 and cover.contains(pymupdf.Point(x, y))
        for painted, cover in covers
    )


def visible_text(page: pymupdf.Page) -> Dict[str, Any]:
    """`page.get_text("dict")` without the lines that lie under a box painted over them."""
    content = page.get_text("dict")
    if not any(kind == "fill-path" for kind, _ in page.get_bboxlog()):
        return content
    covers = [
        (drawing["seqno"], drawing["rect"])
        for drawing in page.get_drawings()
        if "f" in drawing["type"]
        and (drawing.get("fill_opacity") or 0.0) >= 1.0
        and len(drawing["items"]) == 1
        and drawing["items"][0][0] == "re"
        and drawing["rect"].height >= 8.0
    ]
    if not covers:
        return content
    hidden = [
        pymupdf.Rect(span["bbox"]) for span in page.get_texttrace() if _is_covered(span["bbox"], span["seqno"], covers)
    ]
    if not hidden:
        return content
    blocks = []
    for block in content["blocks"]:
        if block.get("type", 0) == 0:
            lines = []
            for line in block["lines"]:
                middle = pymupdf.Point(
                    (line["bbox"][0] + line["bbox"][2]) / 2.0, (line["bbox"][1] + line["bbox"][3]) / 2.0
                )
                if not any(box.contains(middle) for box in hidden):
                    lines.append(line)
            if not lines:
                continue
            if len(lines) < len(block["lines"]):
                boxes = [line["bbox"] for line in lines]
                edges = [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]
                block = {**block, "lines": lines, "bbox": tuple(edges)}
        blocks.append(block)
    return {**content, "blocks": blocks}
