"""The page editor says beside its AI buttons what became of a run."""

import time

from streamlit.testing.v1 import AppTest

from services.background_job_runner import BackgroundJobRunner
from services.studio_background_pipeline import launch_studio_ai_background_job
from services.studio_run_message import page_result_text
from services.thread_manager import ThreadMonitorRegistry

BUDGET = "Organization monthly AI budget cap ($5.00) reached (used $5.00)"


def _panel(book):
    import streamlit as st

    from services import studio_run_message as message

    if st.button("fail"):
        message.remember_outcome(st.session_state, book="A", level="error", text="The AI run failed: budget")
    if st.button("start"):
        message.forget_outcome(st.session_state)
    message.show_outcome(st, book=book)


def test_a_failure_stays_until_the_next_run():
    at = AppTest.from_function(_panel, default_timeout=30, args=("A",)).run()
    assert not at.error
    at.button[0].click().run()
    assert "budget" in at.error[0].value
    assert "budget" in at.run().error[0].value
    assert not at.button[1].click().run().error


def test_a_failure_is_not_shown_for_another_book():
    at = AppTest.from_function(_panel, default_timeout=30, args=("B",)).run()
    assert not at.button[0].click().run().error


def _progress():
    import streamlit as st

    from services.studio_run_message import show_progress

    show_progress(st, lambda: {"fraction": 0.5, "message": "Page 3 of 6"})


def test_progress_tells_where_pause_and_stop_are():
    at = AppTest.from_function(_progress, default_timeout=30).run()
    assert not at.exception and "top of the page" in at.caption[0].value


def test_a_page_the_ai_never_read_is_not_called_clean():
    refused = {"used_fallback": True, "fallback_reason": BUDGET}
    text = page_result_text(refused, changed=False, page_number=34, done="Polished grammar")
    assert BUDGET in text and "not changed" in text and "Polished" not in text
    assert "by rules" in page_result_text(refused, changed=True, page_number=34, done="Polished grammar")
    answered = {"used_fallback": False}
    assert page_result_text(answered, changed=True, page_number=34, done="Polished grammar") == "Polished grammar on Page 34."
    assert "nothing to change" in page_result_text(answered, changed=False, page_number=34, done="Polished grammar")


def test_auto_align_does_not_approve_pages(tmp_path):
    runner = BackgroundJobRunner(store_dir=tmp_path / "store")
    pages = [
        {"page_number": 1, "original_text": "One.", "translated_text": "एक।"},
        {"page_number": 2, "original_text": "Two.", "translated_text": "दो।", "approved": True},
    ]
    job = launch_studio_ai_background_job(
        bg_runner=runner, thread_registry=ThreadMonitorRegistry(), tenant_id="t", user_id="u",
        active_bundle={"source_lang": "eng", "target_lang": "hin", "pages": pages}, action="align", target_lang="hin",
    )
    for _ in range(200):
        snap = runner.get_job("t", job, user_id="u")
        if snap["status"] in ("completed", "failed"):
            break
        time.sleep(0.05)
    assert snap["status"] == "completed"
    assert [bool(p.get("approved")) for p in snap["result_bundle"]["pages"]] == [False, True]
