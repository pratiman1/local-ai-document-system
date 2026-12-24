"""An editor's correction is kept, becomes a glossary term when the editor says so, and serves later editions."""

from __future__ import annotations

import random
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from services.correction_terms import changed_phrases, replace_elsewhere, suggest_terms
from services.editorial_studio import apply_human_edit, open_bundle_in_studio, pair_paragraphs
from services.terminology_store import TerminologyStore
from translation.book_glossary import unify_terms

PAGES = [
    ("The Sultanate ruled the plains from Delhi.", "सलतनत ने दिल्ली से मैदानों पर शासन किया।"),
    ("Taxes of the Sultanate were paid in grain.", "सलतनत के कर अनाज में दिए जाते थे।"),
    ("The river changed its course that year.", "उस वर्ष नदी ने अपना मार्ग बदल लिया।"),
    ("In the end the Sultanate lost the south.", "अंत में सलतनत ने दक्षिण खो दिया।"),
]
PLACE = {"tenant_id": "t1", "book_context": "history", "source_lang": "eng", "target_lang": "hin"}


@pytest.fixture(autouse=True)
def desktop_mode(monkeypatch, tmp_path):
    monkeypatch.setenv("APP_EXECUTION_MODE", "desktop")


def _bundle(**more):
    pages = [{"page_number": i, "original_text": s, "translated_text": t} for i, (s, t) in enumerate(PAGES, 1)]
    return {"pages": pages, "book_context": "history", "source_lang": "eng", "target_lang": "hin", **more}


def _segments():
    state = {}
    open_bundle_in_studio(state, _bundle())
    return state["segments"]


def _correct(segments, index=0):
    segments[index] = apply_human_edit(segments[index], segments[index]["target"].replace("सलतनत", "सल्तनत"))
    return segments


# ---- From a correction to a term ----


def test_correction_leads_to_its_source_term_and_the_other_places():
    segments = _correct(_segments())
    (found,) = suggest_terms(segments, {})
    assert (found.old, found.new, found.sources[0]) == ("सलतनत", "सल्तनत", "Sultanate")
    assert found.elsewhere == ("ch02_p001", "ch04_p001")
    assert suggest_terms(segments, {"sultanate": "सल्तनत"}) == []


def test_new_wording_goes_everywhere_except_into_approved_text():
    segments = _correct(_segments())
    segments[3]["status"] = "approved"
    assert replace_elsewhere(segments, "Sultanate", "सलतनत", "सल्तनत") == ["ch02_p001"]
    assert segments[1]["target"].startswith("सल्तनत के") and segments[1]["status"] == "edited"
    assert "सलतनत" in segments[3]["target"]


def test_rewritten_paragraph_gives_no_terms():
    assert changed_phrases("यह बात उस समय सब लोग जानते थे", "तब हर किसी को इसका पता था") == []


@pytest.mark.parametrize("word, longer", [("రాజ", "రాజు"), ("রাজ", "রাজা"), ("राज", "राजा")])
def test_word_is_not_replaced_inside_a_longer_one(word, longer):
    assert unify_terms(f"{longer} {word}", {word: "X"}) == f"{longer} X"


# ---- Paragraphs side by side ----


def test_page_with_other_paragraph_breaks_keeps_all_its_text():
    sources = ["A heading", "A first paragraph of some length that goes on for a while.", "A second one, also long enough."]
    targets = ["एक शीर्षक", "कुछ लंबाई का पहला अनुच्छेद जो थोड़ी देर तक चलता है। दूसरा भी, काफ़ी लंबा है।"]
    pairs = pair_paragraphs(sources, targets)
    assert "\n\n".join(s for s, _ in pairs) == "\n\n".join(sources)
    assert "\n\n".join(t for _, t in pairs) == "\n\n".join(targets)
    assert pairs[0] == (sources[0], targets[0])
    assert pair_paragraphs(["one"], ["a"] * 9) == [("one", "\n\n".join(["a"] * 9))]


# ---- Editions ----


def _text(changed: float, seed: int = 1) -> str:
    rng = random.Random(seed)
    words = [f"word{rng.randrange(4000)}" for _ in range(12000)]
    other = random.Random(99)
    for start in range(0, len(words), 60):
        if other.random() < changed:
            words[start : start + 60] = [f"new{other.randrange(4000)}" for _ in range(60)]
    return " ".join(words)


@pytest.fixture
def store(tmp_path):
    store = TerminologyStore(tmp_path / "terms.db")
    store.remember_book(tenant_id="t1", book_context="history", source_text=_text(0))
    store.upsert_term(**PLACE, source_term="Sultanate", approved_translation="सल्तनत")
    return store


def test_new_edition_under_another_name_has_the_terms(store):
    new = {**PLACE, "book_context": "final_print_file_v7"}
    assert store.remember_book(tenant_id="t1", book_context=new["book_context"], source_text=_text(0.2)) == ["history"]
    assert store.export_approved_glossary(**new) == {"Sultanate": "सल्तनत"}
    # Its own choice wins, in this edition only.
    store.upsert_term(**new, source_term="sultanate", approved_translation="सुल्तानत")
    assert store.export_approved_glossary(**new) == {"sultanate": "सुल्तानत"}
    assert store.export_approved_glossary(**PLACE) == {"Sultanate": "सल्तनत"}


def test_other_book_and_other_customer_have_none(store):
    store.remember_book(tenant_id="t1", book_context="novel", source_text=_text(0, seed=2))
    store.remember_book(tenant_id="t2", book_context="history2", source_text=_text(0))
    assert store.export_approved_glossary(**{**PLACE, "book_context": "novel"}) == {}
    assert store.export_approved_glossary(**{**PLACE, "tenant_id": "t2", "book_context": "history2"}) == {}


def test_choice_of_a_person_outlasts_the_next_translation(store):
    new = {**PLACE, "book_context": "scan"}
    store.link_edition(tenant_id="t1", book_context="scan", earlier_book="history")
    assert store.export_approved_glossary(**new) == {"Sultanate": "सल्तनत"}
    store.unlink_edition(tenant_id="t1", book_context="scan")
    assert store.remember_book(tenant_id="t1", book_context="scan", source_text=_text(0)) == []


def test_term_removed_in_an_edition_does_not_come_back(store):
    new = {**PLACE, "book_context": "second"}
    store.link_edition(tenant_id="t1", book_context="second", earlier_book="history")
    store.save_glossary(**new, rows=[{"source_term": "Emir", "target_term": "अमीर", "notes": "title"}])
    assert store.export_approved_glossary(**new) == {"Emir": "अमीर"}
    assert store.glossary_rows(**new) == [{"source_term": "Emir", "target_term": "अमीर", "notes": "title"}]


# ---- The screen ----


def _studio(base_dir, tenant_dir):
    from contextlib import nullcontext
    from pathlib import Path
    from types import SimpleNamespace

    import streamlit as st

    import services.tenant_context
    from services.editorial_studio_ui import render_editorial_book_studio

    services.tenant_context.tenant_job_scope = lambda _ctx: nullcontext()
    storage = SimpleNamespace(base_dir=Path(base_dir), get_tenant_root=lambda _ctx: Path(tenant_dir))
    auth = SimpleNamespace(mint_verified_context_for_session=lambda _token: SimpleNamespace(tenant_id="t1"))
    render_editorial_book_studio(
        current_user=SimpleNamespace(username="Meera", role="admin", id=1),
        storage_manager=storage,
        auth_db=auth,
        session_token="x",
        default_target_lang="tam",
    )
    st.session_state["ran"] = True


@pytest.fixture
def studio(tmp_path, monkeypatch):
    import services.tenant_context

    monkeypatch.setattr(services.tenant_context, "tenant_job_scope", services.tenant_context.tenant_job_scope)
    (tmp_path / "tenant").mkdir()
    at = AppTest.from_function(_studio, args=(str(tmp_path), str(tmp_path / "tenant")), default_timeout=60)
    open_bundle_in_studio(at.session_state, _bundle())
    at.session_state["ed_active_stage"] = "correct"
    return SimpleNamespace(at=at.run(), store=TerminologyStore(tmp_path / "book_terminology.db"))


def _press(at, key):
    next(b for b in at.button if b.key.startswith(key)).click()
    at.run()
    assert not at.exception
    return at


def test_typed_correction_is_what_gets_approved(studio):
    at = studio.at
    at.text_area(key="ch01_p001").set_value("सल्तनत ने दिल्ली से मैदानों पर राज किया।")
    _press(at, "ed_app_ch01_p001")
    segment = at.session_state["segments"][0]
    assert (segment["target"], segment["status"]) == ("सल्तनत ने दिल्ली से मैदानों पर राज किया।", "approved")


def test_box_shows_the_text_after_an_ai_polish(studio):
    at = studio.at
    at.session_state["segments"][0]["target"] = "नया पाठ"
    at.run()
    assert at.text_area(key="ch01_p001").value == "नया पाठ"
    assert at.session_state["segments"][0]["target"] == "नया पाठ"


def test_accepted_correction_reaches_the_glossary_of_the_translator(studio):
    at = studio.at
    at.text_area(key="ch01_p001").set_value(PAGES[0][1].replace("सलतनत", "सल्तनत")).run()
    _press(at, "ed_term_yes_")
    assert studio.store.export_approved_glossary(**PLACE) == {"Sultanate": "सल्तनत"}
    assert all("सलतनत" not in s["target"] for s in at.session_state["segments"])
    assert not any(b.key.startswith("ed_term_yes_") for b in at.button)


def test_every_stage_opens(studio):
    for stage in ("setup", "correct", "glossary", "review", "benchmark", "publish"):
        studio.at.session_state["ed_active_stage"] = stage
        studio.at.run()
        assert not studio.at.exception, stage
