from streamlit.testing.v1 import AppTest

from services.runtime_secrets import engine_label


def test_every_engine_the_app_can_use_has_its_own_name():
    assert "DO Serverless (`m1`)" in engine_label("do_inference", "m1")
    assert "Ollama" in engine_label("ollama")
    assert "Gemini" in engine_label("gemini") and "OpenAI" in engine_label("openai")
    assert "Offline" in engine_label("human_only")


def _panel(folder):
    from types import SimpleNamespace

    import streamlit as st

    from services.qa_review_ui import render_studio_qa_and_terminology_panel

    render_studio_qa_and_terminology_panel(
        st,
        active_bundle={"pages": [{"page_number": 1}], "source_lang": "eng", "target_lang": "hin"},
        current_user=SimpleNamespace(id=1, tenant_id="t", username="u", role="admin"),
        sync_bundle_fn=lambda: None,
        storage_base_dir=folder,
    )


def _box(app, label):
    return next(box for box in app.text_input if box.label.startswith(label))


def _save(app):
    next(button for button in app.button if "Save Glossary Term" in button.label).click().run()


def test_a_refused_term_stays_typed_and_a_saved_one_empties_the_form(tmp_path):
    app = AppTest.from_function(_panel, args=(tmp_path,), default_timeout=30).run()
    _box(app, "English Term").input("Child Labour")
    _save(app)
    assert app.error and _box(app, "English Term").value == "Child Labour"

    _box(app, "Approved Hindi").input("बाल श्रम")
    _save(app)
    assert not app.exception and not app.error
    assert _box(app, "English Term").value == "" and _box(app, "Approved Hindi").value == ""
