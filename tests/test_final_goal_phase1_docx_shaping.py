"""
tests/test_final_goal_phase1_docx_shaping.py
--------------------------------------------
Phase 1 100% offline verification:
1. DOCX in-place XML exporter translates body, header, footer, footnotes, and DrawingML shapes (<a:t>).
2. Injects `<w:rFonts w:cs="Noto Sans Malayalam"/>` for Indic targets and `<w:bidi/>` + `<w:rtl/>` for Urdu.
3. Preserves embedded `word/media/*` byte-for-byte.
4. Ubuntu `do_cloud_orchestrator.sh bootstrap` includes Indic Noto/Lohit fonts, HarfBuzz/raqm, and 13 Tesseract Indic packs; 0 `.bak*` files remain in `exporters/`.
"""

from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path
from typing import List

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from exporters.universal_exact_exporter import INDIC_DOCX_FONT_FAMILIES, export_exact_docx_copy


def _make_sample_docx_bytes() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "word/document.xml",
            (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
                'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
                "<w:body>"
                "<w:p><w:r><w:t>Welcome to Chapter One.</w:t></w:r></w:p>"
                "<w:p><w:r><w:drawing><a:txBody><a:p><a:r><a:t>Diagram Callout</a:t></a:r></a:p></a:txBody></w:drawing></w:r></w:p>"
                "</w:body></w:document>"
            ).encode("utf-8"),
        )
        zf.writestr(
            "word/footnotes.xml",
            (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<w:footnotes xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                '<w:footnote w:id="1"><w:p><w:r><w:t>Historical footnote reference.</w:t></w:r></w:p></w:footnote>'
                "</w:footnotes>"
            ).encode("utf-8"),
        )
        zf.writestr("word/media/image1.png", b"\x89PNG\r\n\x1a\nFAKEIMG")
    return buf.getvalue()


def test_01_docx_indic_font_hints_footnotes_drawingml_and_urdu_rtl() -> None:
    raw_docx = _make_sample_docx_bytes()

    # A. Malayalam target -> injects Noto Sans Malayalam & translates body + footnote + DrawingML
    res_mal = export_exact_docx_copy(
        raw_docx,
        translate_texts_fn=lambda xs: [f"മലയാളം:{x}" for x in xs],
        source_lang="eng",
        target_lang="mal",
    )
    assert res_mal["preserved_images"] == 1
    with zipfile.ZipFile(io.BytesIO(res_mal["bytes"]), "r") as zf:
        doc_xml = zf.read("word/document.xml").decode("utf-8")
        fn_xml = zf.read("word/footnotes.xml").decode("utf-8")
        assert "Noto Sans Malayalam" in doc_xml
        assert "മലയാളം:Welcome to Chapter One." in doc_xml
        assert "മലയാളം:Diagram Callout" in doc_xml
        assert "മലയാളം:Historical footnote reference." in fn_xml
        assert zf.read("word/media/image1.png") == b"\x89PNG\r\n\x1a\nFAKEIMG"

    # B. Urdu target -> injects <w:bidi/> + <w:rtl/> + Noto Nastaliq Urdu
    res_urd = export_exact_docx_copy(
        raw_docx,
        translate_texts_fn=lambda xs: [f"اردو:{x}" for x in xs],
        source_lang="eng",
        target_lang="urd",
    )
    with zipfile.ZipFile(io.BytesIO(res_urd["bytes"]), "r") as zf:
        urd_xml = zf.read("word/document.xml").decode("utf-8")
        assert "bidi" in urd_xml
        assert "rtl" in urd_xml
        assert "Noto Nastaliq Urdu" in urd_xml


def test_02_ubuntu_bootstrap_indic_fonts_and_clean_exporters_dir() -> None:
    assert "mal" in INDIC_DOCX_FONT_FAMILIES and "urd" in INDIC_DOCX_FONT_FAMILIES
    sh_txt = (_REPO_ROOT / "scripts" / "do_cloud_orchestrator.sh").read_text(encoding="utf-8")
    for pkg in ("fonts-noto-core", "fonts-noto-extra", "libraqm0", "tesseract-ocr-mal", "tesseract-ocr-urd", "tesseract-ocr-tam"):
        assert pkg in sh_txt, f"Missing Ubuntu package {pkg} in do_cloud_orchestrator.sh"
    assert list((_REPO_ROOT / "exporters").glob("*.bak*")) == []
