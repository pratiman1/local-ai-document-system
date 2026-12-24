import json

from translation.book_glossary import glossary_locked_translate, load_book_glossary
from translation.base_translator import TranslationOutput, Translator
from translation.translation_pipeline import run_translation_job

TERMS = {"Allah": "அல்லாஹ்", "Holy Quran": "திருக்குர்ஆன்"}


def test_load_book_glossary(tmp_path):
    path = tmp_path / "book.json"
    assert load_book_glossary(path) == {}
    path.write_text("not json", encoding="utf-8")
    assert load_book_glossary(path) == {}
    path.write_text(json.dumps({"terms": {"tam": {**TERMS, " ": "x"}}}), encoding="utf-8")
    assert load_book_glossary(path) == {"tam": TERMS}


def test_locked_translate_restores_terms_and_possessives():
    seen = []

    def fake(texts):
        seen.extend(texts)
        return [f"<{t}>" for t in texts]

    out = glossary_locked_translate(fake, TERMS)(["Allah's word in the Holy Quran."])

    assert "Allah" not in seen[0] and "Holy Quran" not in seen[0]
    assert "அல்லாஹ்" in out[0] and "திருக்குர்ஆன்" in out[0]
    assert "'s" not in out[0]


def test_locked_translate_falls_back_when_a_placeholder_is_dropped():
    out = glossary_locked_translate(lambda texts: ["dropped" if "⟦" in t else "plain" for t in texts], TERMS)(
        ["Allah is one."]
    )
    assert out == ["plain"]


class _EchoTranslator(Translator):
    """Prefixes Tamil text and keeps the input, like a model that copies placeholders through."""

    def __init__(self):
        self.inputs = []

    def get_installation_instructions(self, source="eng", target="tam"):
        return ""

    def get_name(self):
        return "echo"

    def is_available(self):
        return True

    def supported_pairs(self):
        return [("eng", "tam")]

    def is_pair_supported(self, source, target):
        return True

    def translate(self, text, source="eng", target="tam"):
        self.inputs.append(text)
        return TranslationOutput(f"தமிழ் {text}", source, target)


def test_translation_job_locks_book_terms():
    translator = _EchoTranslator()
    result = run_translation_job(
        pages=[{"page_number": 1, "text": "They read the Holy Quran and praise Allah every day."}],
        source_lang="eng",
        target_lang="tam",
        translator=translator,
        resume_from_recovery=False,
        extra_glossary=TERMS,
    )
    text = result["translated_pages"][0]["translated_text"]
    assert "அல்லாஹ்" in text and "திருக்குர்ஆன்" in text
    assert not any("Allah" in t for t in translator.inputs if len(t.split()) > 3)
