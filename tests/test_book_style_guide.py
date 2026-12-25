"""One tone and one form of each name for a whole book, and stiff pages first in line. All replies are mocked."""

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.language_profiles import LANGUAGE_PROFILES
from services.ai_model_catalog import BUDGET_TRANSLATION_MODEL, DEFAULT_FRONTIER_LITERARY_MODEL
from services.book_cost_budget import BookBudget
from services.book_quality_state import page_state
from services.book_style_guide import terms_for_page
from services.budget_book_translator import translate_book_within_budget
from services.publishing_pipeline import (
    build_publisher_transcreation_prompt,
    score_human_readability,
    unfinished_page_continuation,
)

SOURCE = "Aunt Ruth met Mohan in the garden. They laughed for a long time. Then it began to rain."
GOOD = "रूथ मौसी बगीचे में मोहन से मिलीं। दोनों देर तक हँसते रहे। फिर बारिश होने लगी।"
STYLE = "A warm family novel for young readers."
GUIDE = {
    "style": STYLE,
    "terms": [
        {"source": "Aunt Ruth", "target": "रूथ मौसी"},
        {"source": "Mohan", "target": "मोहन"},
        {"source": "Nobody Else", "target": "कोई"},
        {"source": "garden", "target": "garden"},
        {"source": "They", "target": "ज़hey"},
        {"source": "rain", "target": "2 बारिश"},
    ],
}


def _pages(count):
    return [{"page_number": n, "original_text": SOURCE, "translated_text": ""} for n in range(1, count + 1)]


def _proof(naturalness=5):
    return json.dumps({"corrections": [], "missing": [], "naturalness": naturalness})


class _Model:
    def __init__(self, guide=json.dumps(GUIDE), translate=lambda _payload: GOOD, proofread=lambda _payload: _proof()):
        self.guide, self.translate, self.proofread = guide, translate, proofread
        self.guides, self.written, self.checked = [], [], []

    def __call__(self, payload):
        system = payload["messages"][0]["content"]
        if "chief editor" in system:
            self.guides.append(payload)
            return self.guide
        if "proofreader" in system:
            self.checked.append(payload)
            return self.proofread(payload)
        self.written.append(payload)
        return self.translate(payload)


def _translate(pages, model, **kwargs):
    kwargs.setdefault("stronger_model", "")
    return translate_book_within_budget(
        pages, source_lang="eng", target_lang="hin", budget=BookBudget(1.0), transport_fn=model, **kwargs
    )


def test_every_page_gets_the_same_tone_and_the_names_that_occur_on_it():
    pages = _pages(9)
    pages[4]["original_text"] = "The house was quiet. Nobody spoke at dinner. The lamps went out early."
    model = _Model()
    _translate(pages, model, max_workers=1)
    assert len(model.guides) == 1
    assert all(STYLE in p["messages"][0]["content"] for p in model.written)
    with_terms = [p["messages"][1]["content"] for p in model.written if "<terms>" in p["messages"][1]["content"]]
    # Unknown sources, terms in the wrong script and terms with digits are left out.
    assert len(with_terms) == 8 and all("<terms>\nAunt Ruth => रूथ मौसी\nMohan => मोहन\n</terms>" in t for t in with_terms)
    assert sum("Mohan => मोहन" in p["messages"][0]["content"] for p in model.checked) == 8


def test_a_term_chosen_by_a_person_wins_and_a_long_glossary_is_not_cut():
    glossary = {**{f"Word{chr(97 + i % 26)}{chr(97 + i // 26)}": "शब्द" for i in range(60)}, "mohan": "मोहनदास"}
    model = _Model()
    _translate(_pages(8), model, glossary=glossary)
    request = model.written[0]["messages"][1]["content"]
    assert "mohan => मोहनदास" in request and "Mohan => मोहन\n" not in request and "Wordaa" not in request


def test_a_continued_book_keeps_its_guide_and_a_changed_book_gets_a_new_one(tmp_path):
    path, model = tmp_path / "hin" / "style_guide.json", _Model()
    _translate(_pages(8), model, guide_path=path)
    _translate(_pages(8), model, guide_path=path)
    assert len(model.guides) == 1
    _translate(_pages(9), model, guide_path=path)
    assert len(model.guides) == 2


@pytest.mark.parametrize("reply", ["", "no json", "[]", '{"style": "", "terms": "x"}'])
def test_a_book_without_a_usable_guide_is_still_translated(tmp_path, reply):
    path = tmp_path / "style_guide.json"
    result = _translate(_pages(8), _Model(guide=reply), guide_path=path)
    assert result["book_quality"]["is_ready"] and not path.exists()


@pytest.mark.parametrize("pages, model_name", [(8, BUDGET_TRANSLATION_MODEL), (200, DEFAULT_FRONTIER_LITERARY_MODEL)])
def test_only_a_long_book_pays_the_stronger_model_for_its_guide(pages, model_name):
    model = _Model()
    _translate(_pages(pages), model, stronger_model=DEFAULT_FRONTIER_LITERARY_MODEL, spend_to_limit=False)
    assert [p["model"] for p in model.guides] == [model_name]


def test_a_short_document_needs_no_guide():
    model = _Model()
    _translate(_pages(3), model)
    assert not model.guides and len(model.written) == 3


# ---- pages that read like a translation ----


STIFF, FLUENT = GOOD.replace("देर तक", "एक लंबे समय के लिए"), GOOD.replace("दोनों", "दोनों वहीं")


def _rate(payload):
    return _proof(2 if "लंबे समय के लिए" in payload["messages"][1]["content"] else 5)


def test_a_stiff_page_is_redone_by_the_stronger_model_before_any_other():
    pages = _pages(12)
    pages[9]["original_text"] = SOURCE.replace("garden", "orchard")
    redone = []

    def write(payload):
        if payload["model"] == BUDGET_TRANSLATION_MODEL:
            return STIFF if "orchard" in payload["messages"][1]["content"].split("<source_text>")[1] else GOOD
        redone.append("orchard" in payload["messages"][1]["content"].split("<source_text>")[1])
        return FLUENT

    result = _translate(
        pages, _Model(translate=write, proofread=_rate), stronger_model=DEFAULT_FRONTIER_LITERARY_MODEL, max_workers=1
    )
    assert redone[0] and not any(redone[1:])
    assert result["pages"][9]["translated_text"] == FLUENT and result["book_quality"]["is_ready"]


def test_a_page_that_stays_stiff_is_not_ready():
    result = _translate(_pages(1), _Model(translate=lambda _p: STIFF, proofread=_rate))
    page = result["pages"][0]
    assert page_state(page) == "needs_review" and page["manual_review_reason"] == "reads_like_a_translation"
    assert not result["book_quality"]["is_ready"]


def test_a_redone_page_that_reads_worse_is_not_used():
    def write(payload):
        return GOOD if payload["model"] == BUDGET_TRANSLATION_MODEL else FLUENT

    def rate(payload):
        return _proof(3 if "वहीं" in payload["messages"][1]["content"] else 4)

    result = _translate(
        _pages(1), _Model(translate=write, proofread=rate), stronger_model=DEFAULT_FRONTIER_LITERARY_MODEL
    )
    assert result["pages"][0]["translated_text"] == GOOD


# ---- the request for one page ----


def test_a_sentence_that_stays_split_is_shown_with_its_continuation():
    pages = _pages(2)
    pages[0]["original_text"] = "They laughed for a long time. Then the old gardener, who had seen everything,\n12"
    pages[1]["original_text"] = "13\nput down his spade and began to sing\n\nThe birds fell silent."
    model = _Model(translate=lambda _p: "वे देर तक हँसते रहे। फिर बूढ़े माली ने, जिसने सब कुछ देखा था,")
    _translate(pages, model, max_workers=1)
    first = next(p for p in model.written if "They laughed" in p["messages"][1]["content"].split("<source_text>")[1])
    assert "<next_page_beginning>\nput down his spade" in first["messages"][1]["content"]
    assert unfinished_page_continuation("It ended there.”", "Next page.") == ""


@pytest.mark.parametrize("lang", sorted(LANGUAGE_PROFILES))
def test_the_tone_follows_the_book_and_no_language_gets_hindi_examples(lang):
    with_style = build_publisher_transcreation_prompt(lang, style=STYLE, has_draft=False)
    assert STYLE in with_style and "academic" not in with_style
    assert "academic" in build_publisher_transcreation_prompt(lang)
    assert ("अधिक" in with_style) is (lang == "hin")


def test_literal_phrases_lower_the_score_in_every_language():
    assert "literal_calques:1" in score_human_readability("", "இது மூலம் செய்யப்பட்டது.", target_lang="tam")["flags"]


def test_a_term_is_found_as_a_word():
    terms = {"Will": "विल", "Ram": "राम", "गाँव": "ଗାଁ"}
    assert terms_for_page("He will call Rams house in the गाँव.", guide_terms=terms) == {"Ram": "राम", "गाँव": "ଗାଁ"}
    assert terms_for_page("Ramesh's Social Workers", approved={"social worker": "x", "Ram": "y"}) == {"social worker": "x"}


def test_the_guide_is_asked_for_the_terms_and_running_titles_of_the_book():
    pages = [
        {"page_number": n, "original_text": f"{n}\n\nHow Gardens Grow\n\nEvery trellis needs a graft union. Some more words here."}
        for n in range(1, 10)
    ]
    model = _Model(guide=json.dumps({"style": STYLE, "terms": [{"source": "Trellis", "target": "जाफ़री"}]}))
    pages[0]["original_text"] += " Trellis work."
    _translate(pages, model, max_workers=1)
    request = model.guides[0]["messages"][1]["content"]
    words = request.split("<recurring_words>")[1].split("; ")
    assert "graft union" in request and "trellis" in request and "every" not in words
    assert "How Gardens Grow" in request.split("<running_titles>")[1].split("</running_titles>")[0]
    assert all("trellis => जाफ़री" in p["messages"][1]["content"] for p in model.written)


def test_a_concept_matches_at_the_start_of_a_sentence_but_a_name_keeps_its_capital():
    from services.book_style_guide import terms_for_page

    terms = {"facet": "पक्ष", "Rose": "रोज़"}
    assert terms_for_page("Facets are listed. A rose is red.", guide_terms=terms) == {"facet": "पक्ष"}


def test_terms_of_the_subject_come_before_ordinary_words():
    from services.book_style_guide import recurring_concepts

    pages = [{"original_text": "The latter course is helpful. Second, see the course."} for _ in range(12)]
    for page in pages[:4]:
        page["original_text"] += " Main Class first. The main class and the graft. Grafts differ. Each graft is a Graft; the main classes stay."
    concepts = recurring_concepts(pages)
    assert "main class" in concepts and concepts.index("graft") < concepts.index("latter")


def test_a_term_that_the_book_only_writes_in_capitals_is_kept():
    pages = [{"page_number": n, "original_text": "The Verbal Plane matters 5 times. Categories matter."} for n in range(1, 10)]
    guide = {"style": STYLE, "terms": [{"source": "verbal plane", "target": "शाब्दिक स्तर"}, {"source": "category", "target": "श्रेणी"}]}
    model = _Model(guide=json.dumps(guide))
    _translate(pages, model, max_workers=1)
    request = model.written[0]["messages"][1]["content"]
    assert "verbal plane => शाब्दिक स्तर" in request and "category => श्रेणी" in request
    assert terms_for_page("Categories matter.", guide_terms={"category": "श्रेणी"}) == {"category": "श्रेणी"}
