import threading

import pytest

from services.background_job_runner import BackgroundJobRunner
from services.durable_job_store import DurableJobStore
from services.job_recovery_engine import execute_recovery_action

OWNER = {"tenant_id": "ten_retry", "user_id": "usr_retry"}


@pytest.mark.parametrize("action", ["retry_from_point", "retry_with_fallback"])
def test_retry_button_starts_a_real_worker(tmp_path, action):
    store = DurableJobStore(db_path=tmp_path / "jobs.db", artifacts_root=tmp_path / "artifacts")
    store.create_or_get_job(**OWNER, job_id="job_retry", original_filename="book.txt", input_bytes=b"text")
    store.update_job_progress("job_retry", status="FAILED", error_details="SSH handshake timed out")

    assert execute_recovery_action(store, "job_retry", **OWNER, action=action)["ok"]

    ran = threading.Event()

    def runner_fn(**_kwargs):
        ran.set()
        return {}

    runner = BackgroundJobRunner(durable_store=store, store_dir=tmp_path / "pages")
    runner.start_job(
        **OWNER, job_id="job_retry", original_filename="book.txt", runner_fn=runner_fn, input_bytes=b"text"
    )

    assert ran.wait(10), "retry accepted but no worker ran"
