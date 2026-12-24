"""One page without a usable translation is kept for review. A model that fails widely still stops the job."""

from __future__ import annotations

from typing import Any, List

import pytest

from services.book_quality_state import NEEDS_REVIEW, page_state
from tests.test_phase16_model_selection_and_script_guard import _BaseMockTranslator
from translation.base_translator import TranslationError, TranslationOutput
from translation.translation_pipeline import TranslationJobError, run_translation_job

HINDI = "नमस्ते, हमारे होटल में आपका स्वागत है।"


class _Translator(_BaseMockTranslator):
    """Leaves text with "untranslated" in English and raises on text with "broken"."""

    def translate(self, text: str, source: str, target: str, **kwargs: Any) -> TranslationOutput:
        if "broken" in text:
            raise TranslationError("empty output")
        out = text if "untranslated" in text else HINDI
        return TranslationOutput(translated_text=out, source_language=source, target_language=target)


class _BatchTranslator(_Translator):
    def translate_batch(self, texts: List[str], source: str, target: str, **kwargs: Any) -> List[TranslationOutput]:
        return [self.translate(t, source, target) for t in texts]


def _pages(count: int, bad: dict):
    return [
        {"page_number": n, "text": f"This page number {n} is {bad.get(n, 'fine')} and welcomes the guest."}
        for n in range(1, count + 1)
    ]


def _translate(pages, translator=None):
    return run_translation_job(
        pages=pages,
        source_lang="eng",
        target_lang="hin",
        translator=translator or _Translator("Mock"),
        resume_from_recovery=False,
    )["translated_pages"]


@pytest.fixture(autouse=True)
def desktop_mode(monkeypatch, tmp_path):
    monkeypatch.setenv("APP_EXECUTION_MODE", "desktop")
    monkeypatch.chdir(tmp_path)


@pytest.mark.parametrize("translator", [_Translator, _BatchTranslator])
@pytest.mark.parametrize("fault", ["untranslated", "broken"])
def test_book_continues_past_one_bad_page(translator, fault):
    pages = _translate(_pages(60, {38: fault}), translator("Mock"))
    assert [p["page_number"] for p in pages] == list(range(1, 61))
    assert [p["page_number"] for p in pages if page_state(p) == NEEDS_REVIEW] == [38]
    assert pages[37]["manual_review_reason"] == "page_not_translated"


@pytest.mark.parametrize("fault", ["untranslated", "broken"])
def test_job_still_stops_when_more_than_a_twentieth_of_the_pages_fail(fault):
    with pytest.raises(TranslationJobError):
        _translate(_pages(60, {n: fault for n in range(10, 14)}))


def test_page_made_of_headers_only_keeps_its_translation():
    units = [
        {"unit_id": f"u{i}", "block_type": "header", "english_text": text, "is_translatable": True}
        for i, text in enumerate(("THE FIRST GREAT PART", "OF A LONG STORY ABOUT GUESTS"))
    ]
    page = _translate([{"page_number": 1, "text": "THE FIRST GREAT PART OF A LONG STORY", "units": units}])[0]
    assert page["translated_text"].count(HINDI) == 2
