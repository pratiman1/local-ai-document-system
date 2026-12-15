"""
tests/test_phase_a_orphan_token_canonical_export.py
---------------------------------------------------
Phase A Automated Acceptance Gate:
  1. 100% verbatim preservation of masked formulas, ISBNs, URLs, dates, PAN IDs,
     and statutory sections across Pass 1 (`export_exact_pdf_copy`) and Pass 2/3
     (`run_blind_human_authenticity_certification`), even when SentencePiece/LLM
     inserts whitespace around placeholders (`⟦ NT000 ⟧`).
  2. `is_human_locked == True` pages are strictly immutable across auto-polish passes.
  3. 0 orphan / test-only dead modules across all production packages.
  4. `preserved_images >= input_images` verified on canonical `build_universal_exact_copy`.
  5. `code_self_audit` == 0 hard violations.
"""

from __future__ import annotations

import ast
import io
from pathlib import Path

import pymupdf
from PIL import Image

from exporters.universal_exact_exporter import build_universal_exact_copy
from services.code_self_audit import run_code_self_audit
from services.human_authenticity_gate import run_blind_human_authenticity_certification
from translation.token_masker import (
    mask_non_translatable_tokens,
    unmask_non_translatable_tokens,
    verify_mask_survival,
)

ROOT = Path(__file__).resolve().parent.parent


def test_token_masker_survives_whitespace_and_bracket_drift():
    src = (
        "See Section 482 CrPC, ISBN 978-0-13-110362-7, PAN ARYPC8070F, "
        "date 03/12/1974, formula H2O, and https://klingua.ai/docs."
    )
    masked, tmap = mask_non_translatable_tokens(src)
    assert len(tmap) >= 6
    # Simulate SentencePiece / LLM injecting spaces & swapping brackets around placeholders
    drifted = masked.replace("⟦", "[ ").replace("⟧", " ]")
    restored = unmask_non_translatable_tokens(drifted, tmap)
    surv = verify_mask_survival(restored, tmap)
    assert surv["all_survived"] is True, f"Dropped tokens: {surv['missing_tokens']}"
    for tok in ("Section 482 CrPC", "978-0-13-110362-7", "ARYPC8070F", "03/12/1974", "H2O", "https://klingua.ai/docs"):
        assert tok in restored


def test_pass2_human_authenticity_honors_human_locked_and_token_mask_survival():
    locked_text = "यह मानव द्वारा लॉक किया गया अनुवाद है।"
    pages = [
        {
            "page_number": 1,
            "original_text": "At the end of the day, she locked this in 2026.",
            "translated_text": locked_text,
            "is_human_locked": True,
        },
        {
            "page_number": 2,
            "original_text": "See Section 482 CrPC and PAN ARYPC8070F in 2026.",
            "translated_text": "दिन के अंत में Section 482 CrPC और ARYPC8070F तथा 2026 देखें।",
            "is_human_locked": False,
        },
    ]

    def _mock_llm(_sys: str, usr: str) -> str:
        # Preserve placeholders verbatim in rewritten Hindi
        lines = [ln for ln in usr.splitlines() if "⟦NT" in ln]
        return lines[-1].replace("दिन के अंत में", "आख़िरकार") if lines else usr

    res = run_blind_human_authenticity_certification(
        pages,
        target_lang="hin",
        auto_polish=True,
        llm_fn=_mock_llm,
    )
    # Page 1 MUST be 100% immutable
    assert res["updated_pages"][0]["translated_text"] == locked_text
    assert res["page_reports"][0].get("human_locked") is True
    # Page 2 MUST preserve all masked tokens verbatim
    p2_out = res["updated_pages"][1]["translated_text"]
    assert "Section 482 CrPC" in p2_out
    assert "ARYPC8070F" in p2_out
    assert "2026" in p2_out


def test_canonical_export_preserves_images_gte_input_images():
    im = Image.new("RGB", (200, 120), (40, 130, 190))
    ibuf = io.BytesIO()
    im.save(ibuf, format="JPEG", quality=90)
    doc = pymupdf.open()
    pg = doc.new_page(width=595, height=842)
    pg.insert_image(pymupdf.Rect(50, 50, 250, 170), stream=ibuf.getvalue())
    pg.insert_text((50, 220), "See ISBN 978-0-13-110362-7 and https://example.org", fontsize=12)
    pdf_bytes = doc.tobytes(deflate=True)
    doc.close()

    res = build_universal_exact_copy(
        original_filename="picture_book.pdf",
        original_file_bytes=pdf_bytes,
        translate_texts_fn=lambda xs: [f"हिन्दी: {x}" for x in xs],
        source_lang="eng",
        target_lang="hin",
        doc_stem="picture_book",
        translate_images=False,
    )
    assert res["preserved_images"] >= 1
    assert res["bytes"].startswith(b"%PDF")


def test_zero_orphan_production_modules_and_zero_code_self_audit_violations():
    prod_dirs = ("services", "web", "exporters", "translation", "ocr", "extractors", "nyayaflow", "invoiceflow", "config")
    entrypoints = [ROOT / "web_app.py", ROOT / "main.py", ROOT / "health_server.py"] + list((ROOT / "ui").glob("*.py")) + list((ROOT / "scripts").glob("*.py"))
    all_prod = {}
    for d in prod_dirs:
        p = ROOT / d
        if not p.exists():
            continue
        for f in sorted(p.rglob("*.py")):
            if f.name == "__init__.py":
                continue
            mod = ".".join(f.relative_to(ROOT).with_suffix("").parts)
            all_prod[mod] = f

    imported = set()
    for f in list(all_prod.values()) + [e for e in entrypoints if e.is_file()]:
        tree = ast.parse(f.read_text(encoding="utf-8", errors="ignore"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    imported.add(a.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module)
                for a in node.names:
                    imported.add(f"{node.module}.{a.name}")

    orphans = [
        str(f.relative_to(ROOT))
        for mod, f in sorted(all_prod.items())
        if not any(imp == mod or imp.startswith(mod + ".") for imp in imported)
    ]
    assert not orphans, f"Orphan production modules remaining: {orphans}"

    sa = run_code_self_audit(ROOT)
    assert sa["hard_violations_count"] == 0, f"code_self_audit hard violations: {sa}"
