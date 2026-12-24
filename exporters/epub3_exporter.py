"""
exporters/epub3_exporter.py
---------------------------
Zero-Dependency EPUB 3 & Bilingual EPUB 3 Exporter + Structural Validator for KLINGUA AI.

Features:
  - Builds valid EPUB 3.0 packages using stdlib `zipfile` + `xml.etree.ElementTree`
    (zero `ebooklib` dependency required on CPU VPS).
  - Preserves caller-supplied original CSS cleanly.
  - Auto-discovers and embeds available Noto Indic fonts (`Noto Sans Devanagari`,
    `Bengali`, `Tamil`, `Telugu`, `Kannada`, `Malayalam`, `Gujarati`) when installed
    on the host, with safe fallback font stacks when absent.
  - Supports both Standard EPUB 3 and Bilingual EPUB 3 (aligned source + target pairs
    in strict immutable segment order `ch01_p001`...).
  - Pre-download structural validator (`validate_epub_bytes`) verifies uncompressed first
    `mimetype`, `META-INF/container.xml`, OPF manifest/spine, and well-formed XHTML.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import html as html_lib
import io
import re
import uuid
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from services.editorial_studio import export_ordered_segments

_XML_ILLEGAL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\uFFFE\uFFFF]")

NOTO_FONT_FAMILIES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("Noto Sans Devanagari", ("NotoSansDevanagari-Regular.ttf", "NotoSansDevanagari-VariableFont_wdth,wght.ttf")),
    ("Noto Sans Bengali", ("NotoSansBengali-Regular.ttf",)),
    ("Noto Sans Tamil", ("NotoSansTamil-Regular.ttf",)),
    ("Noto Sans Telugu", ("NotoSansTelugu-Regular.ttf",)),
    ("Noto Sans Kannada", ("NotoSansKannada-Regular.ttf",)),
    ("Noto Sans Malayalam", ("NotoSansMalayalam-Regular.ttf",)),
    ("Noto Sans Gujarati", ("NotoSansGujarati-Regular.ttf",)),
)

_FONT_SEARCH_DIRS: Tuple[Path, ...] = (
    Path(__file__).resolve().parents[1] / "assets" / "fonts",
    Path("/usr/share/fonts/truetype/noto"),
    Path("/usr/share/fonts/opentype/noto"),
    Path("/usr/local/share/fonts"),
    Path("/Library/Fonts"),
)


def _clean_xml_text(raw: str) -> str:
    return html_lib.escape(_XML_ILLEGAL_RE.sub("", str(raw or "")), quote=True)


def discover_noto_fonts(extra_dirs: Optional[Sequence[Path]] = None) -> List[Tuple[str, Path]]:
    """Finds available Noto Indic `.ttf`/`.otf` font files on the server without crashing."""
    dirs = list(extra_dirs or []) + list(_FONT_SEARCH_DIRS)
    found: List[Tuple[str, Path]] = []
    for family, filenames in NOTO_FONT_FAMILIES:
        matched: Optional[Path] = None
        for d in dirs:
            if not d.is_dir():
                continue
            for fn in filenames:
                cand = d / fn
                if cand.is_file():
                    matched = cand
                    break
            if matched is not None:
                break
        if matched is not None:
            found.append((family, matched))
    return found


def build_epub3_bytes(
    segments: Sequence[Dict[str, Any]],
    *,
    title: str = "KLINGUA AI Translated Book",
    author: str = "",
    language: str = "hi",
    contents_title: str = "Table of Contents",
    bilingual: bool = False,
    original_css: str = "",
    transparency_card: Optional[Dict[str, Any]] = None,
    embed_noto_fonts: bool = True,
) -> bytes:
    """Builds a valid EPUB 3 (or Bilingual EPUB 3) package in strict immutable segment order."""
    ordered = export_ordered_segments(segments)
    by_chapter: Dict[int, List[Dict[str, Any]]] = {}
    for seg in ordered:
        by_chapter.setdefault(int(seg.get("chapter", 1)), []).append(seg)

    if not by_chapter:
        by_chapter[1] = [{
            "id": "ch01_p001",
            "chapter": 1,
            "chapter_title": "Chapter 1",
            "source": "",
            "target": "Empty document.",
        }]

    book_uuid = f"urn:uuid:{uuid.uuid4()}"
    modified_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    fonts = discover_noto_fonts() if embed_noto_fonts else []

    # Build CSS (preserving original CSS + Noto @font-face rules)
    font_face_blocks: List[str] = []
    font_stack_names: List[str] = []
    for idx_f, (fam, fpath) in enumerate(fonts):
        href = f"fonts/{fpath.name}"
        font_face_blocks.append(
            f'@font-face {{ font-family: "{fam}"; src: url("{href}"); font-weight: normal; font-style: normal; }}'
        )
        font_stack_names.append(f'"{fam}"')
    for fam, _ in NOTO_FONT_FAMILIES:
        quoted = f'"{fam}"'
        if quoted not in font_stack_names:
            font_stack_names.append(quoted)
    font_stack_names.append("sans-serif")

    base_css = "\n".join(font_face_blocks) + f"""
body {{
    font-family: {", ".join(font_stack_names)};
    line-height: 1.65;
    margin: 1.2em;
    color: #111827;
}}
h1, h2 {{ margin-top: 1.2em; margin-bottom: 0.6em; }}
p.segment {{ margin: 0.65em 0; }}
div.bilingual-pair {{
    margin: 0.9em 0;
    padding: 0.6em 0.8em;
    border-left: 3px solid #2563EB;
    background: #F8FAFC;
}}
p.src-text {{ color: #475569; font-size: 0.92em; margin: 0 0 0.35em 0; }}
p.tgt-text {{ color: #0F172A; font-size: 1.02em; margin: 0; }}
div.transparency-card {{
    margin-top: 2em;
    padding: 0.8em 1em;
    border: 1px solid #CBD5E1;
    border-radius: 6px;
    background: #F1F5F9;
    font-size: 0.9em;
}}
"""
    full_css = (original_css.strip() + "\n\n" + base_css.strip()).strip() if original_css else base_css.strip()

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        # 1. EPUB 3 spec requires uncompressed `mimetype` as the VERY FIRST entry
        zf.writestr("mimetype", b"application/epub+zip", compress_type=zipfile.ZIP_STORED)

        # 2. META-INF/container.xml
        zf.writestr(
            "META-INF/container.xml",
            """<?xml version="1.0" encoding="UTF-8"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles>
    <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>
  </rootfiles>
</container>
""",
        )

        # 3. Stylesheet & embedded Noto fonts
        zf.writestr("OEBPS/styles.css", full_css.encode("utf-8"))
        manifest_items: List[str] = [
            '<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>',
            '<item id="css" href="styles.css" media-type="text/css"/>',
        ]
        for f_idx, (_fam, fpath) in enumerate(fonts, start=1):
            try:
                zf.writestr(f"OEBPS/fonts/{fpath.name}", fpath.read_bytes())
                mtype = "font/otf" if fpath.suffix.lower() == ".otf" else "font/ttf"
                manifest_items.append(
                    f'<item id="font_{f_idx}" href="fonts/{_clean_xml_text(fpath.name)}" media-type="{mtype}"/>'
                )
            except OSError as _sup_exc:
                from services.runtime_incident_store import record_runtime_incident as _rec_inc
                _rec_inc("exporters.epub3_exporter", "line_184", _sup_exc, severity="debug")
                continue

        # 4. Chapter XHTML files in strict chapter & segment order
        spine_items: List[str] = []
        nav_links: List[str] = []
        sorted_ch_nums = sorted(by_chapter.keys())
        for ch_num in sorted_ch_nums:
            ch_segs = by_chapter[ch_num]
            ch_title = str(ch_segs[0].get("chapter_title") or f"Chapter {ch_num}")
            ch_href = f"ch{ch_num:02d}.xhtml"
            ch_id = f"ch{ch_num:02d}"
            body_parts: List[str] = [f"<h1>{_clean_xml_text(ch_title)}</h1>"]
            for seg in ch_segs:
                sid = _clean_xml_text(seg.get("id") or "")
                src_t = _clean_xml_text(seg.get("source") or "")
                tgt_t = _clean_xml_text(seg.get("target") or seg.get("source") or "")
                if bilingual:
                    body_parts.append(
                        f'<div class="bilingual-pair" id="{sid}">'
                        f'<p class="src-text">{src_t}</p>'
                        f'<p class="tgt-text">{tgt_t}</p>'
                        f"</div>"
                    )
                else:
                    body_parts.append(f'<p class="segment" id="{sid}">{tgt_t}</p>')

            # Append Transparency Card at end of final chapter if provided
            if ch_num == sorted_ch_nums[-1] and isinstance(transparency_card, dict):
                body_parts.append(
                    '<div class="transparency-card">'
                    f"<p><strong>{_clean_xml_text(transparency_card.get('statement', 'This book uses AI draft + Human Review.'))}</strong></p>"
                    f"<p>Engine: {_clean_xml_text(transparency_card.get('engine_used', ''))} | "
                    f"Editor: {_clean_xml_text(transparency_card.get('editor_name', ''))} | "
                    f"Edit %: {_clean_xml_text(str(transparency_card.get('edit_percentage', 0)))}% | "
                    f"QA Score: {_clean_xml_text(str(transparency_card.get('qa_score', 0)))}/100 | "
                    f"Date: {_clean_xml_text(transparency_card.get('date', ''))}</p>"
                    "</div>"
                )

            xhtml = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="{_clean_xml_text(language)}">
<head>
  <meta charset="utf-8"/>
  <title>{_clean_xml_text(ch_title)}</title>
  <link rel="stylesheet" type="text/css" href="styles.css"/>
</head>
<body>
  {"".join(body_parts)}
</body>
</html>
"""
            zf.writestr(f"OEBPS/{ch_href}", xhtml.encode("utf-8"))
            manifest_items.append(
                f'<item id="{ch_id}" href="{ch_href}" media-type="application/xhtml+xml"/>'
            )
            spine_items.append(f'<itemref idref="{ch_id}"/>')
            nav_links.append(f'<li><a href="{ch_href}">{_clean_xml_text(ch_title)}</a></li>')

        # 5. EPUB 3 Navigation Document (`OEBPS/nav.xhtml`)
        nav_xhtml = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" xml:lang="{_clean_xml_text(language)}">
<head>
  <meta charset="utf-8"/>
  <title>{_clean_xml_text(title)}</title>
  <link rel="stylesheet" type="text/css" href="styles.css"/>
</head>
<body>
  <nav epub:type="toc" id="toc">
    <h1>{_clean_xml_text(contents_title)}</h1>
    <ol>
      {"".join(nav_links)}
    </ol>
  </nav>
</body>
</html>
"""
        zf.writestr("OEBPS/nav.xhtml", nav_xhtml.encode("utf-8"))

        # 6. OPF Package Document (`OEBPS/content.opf`)
        opf_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="bookid">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:identifier id="bookid">{_clean_xml_text(book_uuid)}</dc:identifier>
    <dc:title>{_clean_xml_text(title)}</dc:title>
    {f"<dc:creator>{_clean_xml_text(author)}</dc:creator>" if author else ""}
    <dc:language>{_clean_xml_text(language)}</dc:language>
    <meta property="dcterms:modified">{modified_iso}</meta>
  </metadata>
  <manifest>
    {"".join(manifest_items)}
  </manifest>
  <spine>
    {"".join(spine_items)}
  </spine>
</package>
"""
        zf.writestr("OEBPS/content.opf", opf_xml.encode("utf-8"))

    return buf.getvalue()


def validate_epub_bytes(epub_bytes: bytes) -> Dict[str, Any]:
    """
    Validates EPUB 3 structural compliance before download:
      1. Valid ZIP archive
      2. First entry is uncompressed `mimetype` == `application/epub+zip`
      3. Valid `META-INF/container.xml` & `OEBPS/content.opf`
      4. All manifest files exist in archive and all chapter XHTML files parse as valid XML
    """
    errors: List[str] = []
    chapter_count = 0
    embedded_fonts: List[str] = []

    if not epub_bytes:
        return {"valid": False, "errors": ["EPUB payload is empty."], "chapter_count": 0, "embedded_fonts": []}

    try:
        with zipfile.ZipFile(io.BytesIO(epub_bytes), "r") as zf:
            infos = zf.infolist()
            names = set(zf.namelist())
            if not infos or infos[0].filename != "mimetype":
                errors.append("First ZIP entry must be 'mimetype'.")
            else:
                if infos[0].compress_type != zipfile.ZIP_STORED:
                    errors.append("'mimetype' must be stored uncompressed.")
                if zf.read("mimetype") != b"application/epub+zip":
                    errors.append("'mimetype' content must be 'application/epub+zip'.")

            if "META-INF/container.xml" not in names:
                errors.append("Missing META-INF/container.xml.")
            else:
                try:
                    ET.fromstring(zf.read("META-INF/container.xml"))
                except ET.ParseError as pe:
                    errors.append(f"Invalid container.xml: {pe}")

            if "OEBPS/content.opf" not in names:
                errors.append("Missing OEBPS/content.opf.")
            else:
                try:
                    opf_root = ET.fromstring(zf.read("OEBPS/content.opf"))
                    ns = {"opf": "http://www.idpf.org/2007/opf"}
                    for item in opf_root.findall(".//opf:manifest/opf:item", ns):
                        href = item.attrib.get("href", "")
                        mtype = item.attrib.get("media-type", "")
                        full = f"OEBPS/{href}"
                        if full not in names:
                            errors.append(f"Missing manifest item: {full}")
                            continue
                        if mtype == "application/xhtml+xml":
                            try:
                                ET.fromstring(zf.read(full))
                                if href != "nav.xhtml":
                                    chapter_count += 1
                            except ET.ParseError as pe:
                                errors.append(f"Invalid XHTML in {full}: {pe}")
                        elif mtype.startswith("font/"):
                            embedded_fonts.append(href)
                except ET.ParseError as pe:
                    errors.append(f"Invalid content.opf: {pe}")
    except zipfile.BadZipFile:
        errors.append("Archive is not a valid ZIP/EPUB file.")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "chapter_count": chapter_count,
        "embedded_fonts": embedded_fonts,
    }
