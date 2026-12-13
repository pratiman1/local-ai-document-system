"""
tests/test_file_naming.py
-------------------------
100% offline verification for the Global-Standard Self-Describing Output File Naming
Convention (`services/file_naming.py`).
"""

from __future__ import annotations

import ast
from pathlib import Path

from services.file_naming import (
    ISO_LANG_MAP,
    build_standard_output_filename,
    parse_standard_filename,
    resolve_stage_token,
    sanitize_title_slug,
    to_iso_lang_tag,
)


def test_iso_lang_mapping_covers_indian_and_world_languages():
    assert to_iso_lang_tag("eng") == "EN"
    assert to_iso_lang_tag("hin") == "HI"
    assert to_iso_lang_tag("mar") == "MR"
    assert to_iso_lang_tag("ben") == "BN"
    assert to_iso_lang_tag("tam") == "TA"
    assert to_iso_lang_tag("tel") == "TE"
    assert to_iso_lang_tag("urd") == "UR"
    assert to_iso_lang_tag("guj") == "GU"
    assert to_iso_lang_tag("kan") == "KN"
    assert to_iso_lang_tag("mal") == "ML"
    assert len(ISO_LANG_MAP) >= 24


def test_build_and_roundtrip_parse_standard_filename():
    fname = build_standard_output_filename(
        "Bhagavad Gita: Chapter 1.pdf",
        source_lang="eng",
        target_lang="hin",
        stage="HUMAN-CERTIFIED",
        ext="pdf",
        version=2,
        date_str="20261213",
    )
    assert fname == "Bhagavad-Gita-Chapter-1_EN-to-HI_HUMAN-CERTIFIED_20261213_v2.pdf"
    assert " " not in fname

    parsed = parse_standard_filename(fname)
    assert parsed["is_standard"] is True
    assert parsed["title_display"] == "Bhagavad Gita Chapter 1"
    assert parsed["source_code"] == "EN"
    assert parsed["target_code"] == "HI"
    assert parsed["stage"] == "HUMAN-CERTIFIED"
    assert parsed["date_iso"] == "2026-12-13"
    assert parsed["version"] == 2
    assert parsed["ext"] == "pdf"


def test_windows_reserved_names_and_efiling_45_char_strict_cap():
    assert sanitize_title_slug("CON") != "CON"
    assert sanitize_title_slug("AUX") != "AUX"

    strict_name = build_standard_output_filename(
        "Very Long High Court Writ Petition Civil Appeal Annexure Bundle 2026",
        source_lang="hin",
        target_lang="eng",
        stage="TRUE-COPY",
        ext="pdf",
        date_str="20261213",
        efiling_strict=True,
    )
    assert len(strict_name) <= 45
    assert strict_name.endswith(".pdf")
    assert "_HI-to-EN_" in strict_name or "_HI-EN_" in strict_name


def test_resolve_stage_token_prioritizes_human_certified_over_proofread_and_draft():
    assert resolve_stage_token({"benchmark_report": {"passed": True}}) == "HUMAN-CERTIFIED"
    assert resolve_stage_token({"proofreading_complete": True}) == "PROOFREAD"
    assert resolve_stage_token({}, is_bilingual=True, is_epub3=True) == "BILINGUAL-EPUB3"
    assert resolve_stage_token({}, is_epub3=True) == "EPUB3-FINAL"
    assert resolve_stage_token({}, is_flipbook=True) == "FLIPBOOK"
    assert resolve_stage_token({}, is_exact=True) == "EXACT-DRAFT"


def test_file_naming_module_is_headless():
    tree = ast.parse(Path("services/file_naming.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(("PySide6", "ui."))
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith(("PySide6", "ui."))
