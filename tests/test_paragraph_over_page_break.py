"""A paragraph that runs over a page break is translated whole, and each page keeps its own part."""

from __future__ import annotations

from typing import Any, List

import pymupdf as fitz
import pytest

from extractors.block_preparer import build_document_translation_units_from_path
from services.book_quality_state import NEEDS_REVIEW, page_state
from tests.test_phase16_model_selection_and_script_guard import _BaseMockTranslator
from translation.base_translator import TranslationError, TranslationOutput
from translation.page_joins import CONTINUATION, give_back_joined_text
from translation.translation_pipeline import run_translation_job

FIRST = "The manager walked slowly through the long hall and looked at every one of the old paintings, and"
REST = "then she sat down beside the window to read. The letter had come that morning. Nobody else knew of it."
LAST = "A new day began for the hotel. The guests came down to breakfast early."


_LETTERS = "कखगघचछजझटठडढणतथदधनपफबभमयरलवशसह"


class _Translator(_BaseMockTranslator):
    """Gives one Hindi word for each source word, so that lost text can be counted."""

    def __init__(self, broken: str = ""):
        super().__init__("Mock")
        self.seen: List[str] = []
        self.broken = broken

    def translate(self, text: str, source: str, target: str, **kwargs: Any) -> TranslationOutput:
        self.seen.append(text)
        if self.broken and self.broken in text:
            raise TranslationError("empty output")
        out = " ".join("शब्द" + _LETTERS[i % 30] + ("।" if w.endswith(".") else "") for i, w in enumerate(text.split()))
        return TranslationOutput(translated_text=out, source_language=source, target_language=target)


@pytest.fixture(autouse=True)
def desktop_mode(monkeypatch, tmp_path):
    monkeypatch.setenv("APP_EXECUTION_MODE", "desktop")
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def book(tmp_path):
    doc = fitz.open()
    for text in (FIRST, REST, LAST):
        page = doc.new_page(width=400, height=600)
        page.insert_textbox(fitz.Rect(50, 200, 350, 400), text, fontsize=11)
    path = tmp_path / "book.pdf"
    doc.save(path)
    doc.close()
    return path


def _translate(book, translator, numbers=(1, 2, 3)):
    texts = {1: FIRST, 2: REST, 3: LAST}
    return run_translation_job(
        pages=[{"page_number": n, "text": texts[n]} for n in numbers],
        source_lang="eng",
        target_lang="hin",
        translator=translator,
        pdf_path=str(book),
        resume_from_recovery=False,
    )["translated_pages"]


def _words(text: str) -> int:
    return text.count("शब्द")


def test_units_keep_the_place_of_the_joined_part(book):
    pages = build_document_translation_units_from_path(str(book))["pages"]
    assert pages["1"][-1]["english_text"].endswith("Nobody else knew of it.")
    assert [u["block_type"] for u in pages["2"]] == [CONTINUATION]
    assert not pages["2"][0]["is_translatable"]


def test_each_page_gets_its_own_part_back(book):
    translator = _Translator()
    pages = _translate(book, translator)
    assert any(FIRST in seen and REST in seen for seen in translator.seen), "translated as one text"
    first, second, third = (_words(p["translated_text"]) for p in pages)
    assert first + second == len(f"{FIRST} {REST}".split())
    assert abs(first - len(FIRST.split())) <= 3
    assert third == len(LAST.split())
    for page, source in zip(pages, (FIRST, REST, LAST)):
        assert [u["english_text"] for u in page["units"]] == [source]
        assert [u["translated_text"] for u in page["units"]] == [b["translated_text"] for b in page["translated_blocks"]]
        assert page_state(page) != NEEDS_REVIEW


def test_page_is_translated_alone_when_the_page_before_is_not_in_the_job(book):
    page = _translate(book, _Translator(), numbers=(2, 3))[0]
    assert _words(page["translated_text"]) == len(REST.split())


def test_page_left_without_its_part_is_kept_for_review(book):
    page = _translate(book, _Translator(broken="Nobody else"), numbers=(2, 3))[0]
    assert page_state(page) == NEEDS_REVIEW


def test_units_saved_by_an_earlier_version_are_built_again(book):
    from services.cache_manager import save_document_units

    old = build_document_translation_units_from_path(str(book))
    old.pop("unit_format")
    old["pages"]["2"] = []
    save_document_units(str(book), old, target_lang="hin")
    assert _words(_translate(book, _Translator())[1]["translated_text"]) > 0


def test_cut_prefers_the_end_of_a_sentence():
    unit = {
        "block_type": "paragraph",
        "english_text": "One two three. Four five six.",
        "translated_text": "एक दो तीन। चार पाँच छह।",
        "meta": {"continues_on_page": 2, "own_text": "One two three. Fo"},
    }
    rest = {"block_type": CONTINUATION, "english_text": "ur five six.", "meta": {"joined_type": "paragraph"}}
    pages = [{"page_number": 1, "units": [unit]}, {"page_number": 2, "units": [rest]}]
    assert give_back_joined_text(pages, lambda text: "") == ({1, 2}, set())
    assert [p["translated_text"] for p in pages] == ["एक दो तीन।", "चार पाँच छह।"]
