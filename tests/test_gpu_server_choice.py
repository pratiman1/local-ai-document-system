import pytest

from services import batch_book_run
from services.batch_book_pipeline import BookBatch
from services.do_cloud_controller import DO_DROPLET_PRESETS
from services.gpu_ephemeral_orchestrator import GPU_SERVERS


def test_every_offered_server_can_be_ordered():
    assert all(slug in DO_DROPLET_PRESETS for slug, _price in GPU_SERVERS.values())


def test_a_resumed_batch_keeps_its_server(tmp_path):
    batch = BookBatch.for_books(tmp_path, [("a.pdf", b"one")], source_lang="eng", languages=["hin"])
    assert batch.server == "H100"
    batch.server = "H200"
    batch.remember_job("job1")
    assert BookBatch.of_job(tmp_path, "job1").server == "H200"


@pytest.mark.parametrize("server", ["H100", "H200"])
def test_the_chosen_server_is_rented_with_its_own_time_limit(monkeypatch, tmp_path, server):
    asked = {}
    monkeypatch.setattr(batch_book_run, "h100_server_ready", lambda: True)
    monkeypatch.setattr(batch_book_run, "_do_token", lambda: "dop_v1_x")
    monkeypatch.setenv("LOCALAI_NODE1_DROPLET_ID", "1")
    monkeypatch.setattr(batch_book_run, "EphemeralGpuLease", lambda **kwargs: asked.update(kwargs))
    batch_book_run.rent_h100(None, None, repo_root=tmp_path, max_usd=44.7, pages=1, server=server)
    assert asked["server"] == server
    assert asked["max_runtime_minutes"] == int(44.7 / GPU_SERVERS[server][1] * 60) + 15


def _screen():
    from services import translation_choice_ui as ui

    ui.render_translation_choice(key="engine", book_pages=[400], languages=["hin"], all_pdf=True, default=ui.H100)


def test_the_screen_offers_h200_and_remembers_it(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(batch_book_run, "h100_server_ready", lambda: True)
    app = AppTest.from_function(_screen, default_timeout=30).run()
    server = next(radio for radio in app.radio if radio.label == "Server")
    assert app.session_state["gpu_server"] == "H100"
    server.set_value("H200").run()
    assert not app.exception and app.session_state["gpu_server"] == "H200"
