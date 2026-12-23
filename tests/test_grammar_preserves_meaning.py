"""The grammar pass must never change what the author said."""

import pytest

from services.language_grammar_checker import check_and_fix_language_grammar as fix


@pytest.mark.parametrize(
    "lang,text",
    [
        ("hin", "वह धीरे धीरे चलता है।"),
        ("mar", "तो हळू हळू चालतो।"),
        ("ben", "সে ধীরে ধীরে হাঁটে।"),
        ("tam", "வேறு வேறு வழிகள் உள்ளன."),
        ("tel", "వేరు వేరు మార్గాలు ఉన్నాయి."),
        ("kan", "ಬೇರೆ ಬೇರೆ ದಾರಿಗಳಿವೆ."),
        ("mal", "പതുക്കെ പതുക്കെ നടക്കുക."),
        ("guj", "તે ધીમે ધીમે ચાલે છે."),
        ("urd", "وہ آہستہ آہستہ چلتا ہے۔"),
        ("eng", "He had had enough of that that day."),
        ("mal", "ഒന്ന് ... രണ്ട്"),
    ],
)
def test_correct_text_is_not_reworded(lang, text):
    out = fix(text, lang)["corrected_text"]
    assert out.replace(" ...", "...") == text.replace(" ...", "...")


def test_rupee_abbreviation_keeps_its_period():
    assert "रु. 500" in fix("मूल्य रु. 500 है.", "hin")["corrected_text"]


def test_accidental_english_repeat_is_still_removed():
    assert fix("open the the file", "eng")["corrected_text"] == "open the file"


def test_polish_stops_calling_a_provider_that_never_answers():
    from services.publishing_pipeline import PROVIDER_FAILURE_LIMIT, run_literary_copy_editor_pass

    calls = []

    def dead_provider(payload):
        calls.append(1)
        raise TimeoutError("no balance")

    pages = [
        {"page_number": n, "original_text": "The law is clear.", "translated_text": "कानून स्पष्ट है।"}
        for n in range(1, 61)
    ]
    result = run_literary_copy_editor_pass(
        pages, target_lang="hin", mode="all_pages", transport_fn=dead_provider, max_workers=1
    )

    assert len(calls) == PROVIDER_FAILURE_LIMIT
    assert len(result["pages"]) == 60
    assert all(p["translated_text"] == "कानून स्पष्ट है।" for p in result["pages"])
    assert all(p.get("needs_manual_review") for p in result["pages"])
