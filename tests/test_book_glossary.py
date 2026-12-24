"""One book, one word per term, without hiding anything from the translation model."""

import json

import pymupdf

from exporters.universal_exact_exporter import export_exact_pdf_copy
from translation.book_glossary import load_term_variants, unify_terms

VARIANTS = {"भगवान": "ईश्वर", "भगवानों": "ईश्वरों"}


def test_load_term_variants(tmp_path):
    path = tmp_path / "book.json"
    assert load_term_variants(path) == {}
    path.write_text("not json", encoding="utf-8")
    assert load_term_variants(path) == {}
    path.write_text(json.dumps({"terms": {"tam": {"Allah": "x"}}}), encoding="utf-8")
    assert load_term_variants(path) == {}
    path.write_text(json.dumps({"variants": {"hin": {**VARIANTS, " ": "x"}}}), encoding="utf-8")
    assert load_term_variants(path) == {"hin": VARIANTS}


def test_only_whole_words_are_replaced():
    assert unify_terms("भगवान की कृपा। भगवान।", VARIANTS) == "ईश्वर की कृपा। ईश्वर।"
    assert unify_terms("भगवानदास और भगवानों", VARIANTS) == "भगवानदास और ईश्वरों"


def test_exact_pdf_uses_the_preferred_word():
    doc = pymupdf.open()
    doc.new_page().insert_text((100, 200), "God is merciful to every one of His creatures.", fontsize=11)

    result = export_exact_pdf_copy(
        doc.tobytes(), translate_texts_fn=lambda texts: ["भगवान दयालु है" for _ in texts],
        target_lang="hin", term_variants=VARIANTS,
    )

    assert list(result["translated_regions"].values()) == ["ईश्वर दयालु है"]
