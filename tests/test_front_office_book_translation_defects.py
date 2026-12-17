"""
Regression tests for the 3-page "Front Office Management-I" Hindi output defects:

1. Exact-copy region translation bypassed Hindi domain rules -> "सामने का कार्यालय" instead of
   "फ्रंट ऑफिस" (both live-translated regions AND Translation-Memory hits).
2. Diagram OCR (`--psm 11` on colour image) found 0 labels on the Page 2 pyramid and missed the
   bottom row of the Page 3 skills chart (dark text on coloured bands).
3. Side-box labels leaked bilingual English brackets: "[महत्वपूर्ण (Important)]:".
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import pytest
from PIL import Image

from exporters.universal_exact_exporter import _translate_unique_texts

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tests" / "fixtures"


def _literal_front_office_translator(texts):
    return ["सामने का कार्यालय विभाग क्या है?" if "Front Office" in t else "अग्रिम कार्यालय और अन्य प्रभाग" for t in texts]


def test_exact_copy_regions_apply_hindi_domain_rules():
    out = _translate_unique_texts(
        ["What is Front Office Department?", "The front office and other divisions"],
        _literal_front_office_translator,
        source_lang="eng",
        target_lang="hin",
        domain="hospitality",
    )
    assert all("सामने का कार्यालय" not in o and "अग्रिम कार्यालय" not in o for o in out)
    assert "फ्रंट ऑफिस" in out[0] and "फ्रंट ऑफिस" in out[1]


def test_tm_cache_hits_also_get_domain_rules():
    class _TM:
        def get(self, key):
            return "सामने का कार्यालय विभाग क्या है?"

        def put_many(self, *a, **k):
            pass

    out = _translate_unique_texts(
        ["What is Front Office Department?"],
        lambda texts: (_ for _ in ()).throw(AssertionError("must be served from TM")),
        source_lang="eng",
        target_lang="hin",
        domain="hospitality",
        tm_cache=_TM(),
    )
    assert "फ्रंट ऑफिस" in out[0] and "सामने का कार्यालय" not in out[0]


def test_non_hindi_target_is_untouched():
    out = _translate_unique_texts(
        ["What is Front Office Department?"],
        lambda texts: ["फ्रंट ऑफिस विभाग म्हणजे काय?"],
        source_lang="eng",
        target_lang="mar",
        domain="hospitality",
    )
    assert out == ["फ्रंट ऑफिस विभाग म्हणजे काय?"]


@pytest.mark.skipif(shutil.which("tesseract") is None, reason="Tesseract not installed")
def test_real_book_diagram_labels_all_detected():
    from exporters.image_text_translator import extract_diagram_word_boxes, group_ocr_words_into_labels

    pyr = Image.open(FIX / "diagram_pyramid_p2.png").convert("RGB")
    pyr_txt = " ".join(g["text"] for g in group_ocr_words_into_labels(extract_diagram_word_boxes(pyr)))
    for lbl in ("Top", "Middle", "Junior", "Supervisors", "Operations"):
        assert lbl in pyr_txt, f"Pyramid label {lbl!r} missing: {pyr_txt!r}"

    sk = Image.open(FIX / "diagram_skills_p3.jpeg").convert("RGB")
    sk_txt = " ".join(g["text"] for g in group_ocr_words_into_labels(extract_diagram_word_boxes(sk)))
    for lbl in ("Conceptual", "Technical", "Management", "Supervisory", "Operation"):
        assert lbl in sk_txt, f"Skills label {lbl!r} missing: {sk_txt!r}"


def test_sidebox_labels_have_no_english_brackets():
    for rel in ("translation/translation_pipeline.py", "exporters/pdf_reconstructor.py"):
        src = (ROOT / rel).read_text(encoding="utf-8")
        for block in re.findall(r"sidebox_label_map = \{(.*?)\}", src, flags=re.S):
            assert not re.search(r"\((?:Important|Tips|Hint|Note|Caution|Warning|Do You Know\?|Did You Know\?)\)", block)
    assert '[{out_lbl}]:' not in (ROOT / "translation/translation_pipeline.py").read_text(encoding="utf-8")
