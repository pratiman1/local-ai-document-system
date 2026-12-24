"""Job records written under /root must be read at today's storage folder, without being rewritten."""

import inspect
import json
from pathlib import Path

from services.durable_job_store import DurableJobStore
from services.legacy_paths import LEGACY_STORAGE_ROOT, rebase_stored_paths


def test_record_paths_are_translated_on_read(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAI_STORAGE_ROOT", str(tmp_path))
    old = f"{LEGACY_STORAGE_ROOT}/durable_jobs/t/u/job/out.docx"
    record = {"final_output_path": old, "outcome_artifacts_json": json.dumps({"docx": old}), "page_count": 3}

    out = rebase_stored_paths(record)

    expected = (Path(tmp_path).resolve() / "durable_jobs/t/u/job/out.docx").as_posix()
    assert out["final_output_path"] == expected
    assert json.loads(out["outcome_artifacts_json"]) == {"docx": expected}
    assert out["page_count"] == 3


def test_job_rows_use_the_translation():
    assert "rebase_stored_paths" in inspect.getsource(DurableJobStore._row_to_dict)
