"""Job records written under /root must be read at today's storage folder, without being rewritten."""

import inspect
import json
from pathlib import Path

import pytest

from services.durable_job_store import DurableJobStore
from services.legacy_paths import rebase_stored_paths

APP = "/root/local-ai-document-system"


@pytest.mark.parametrize("old_root", ["shared/storage", "storage", "current/storage", "releases/33266cc/storage"])
def test_every_old_name_of_the_storage_folder_is_translated(old_root, tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAI_STORAGE_ROOT", str(tmp_path))
    old = f"{APP}/{old_root}/durable_jobs/t/u/job/out.docx"
    record = {"final_output_path": old, "outcome_artifacts_json": json.dumps({"docx": old}), "page_count": 3}

    out = rebase_stored_paths(record)

    expected = (Path(tmp_path).resolve() / "durable_jobs/t/u/job/out.docx").as_posix()
    assert out["final_output_path"] == expected
    assert json.loads(out["outcome_artifacts_json"]) == {"docx": expected}
    assert out["page_count"] == 3


def test_other_paths_are_left_alone(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAI_STORAGE_ROOT", str(tmp_path))
    record = {"note": f"{APP}/storage_old/x and {APP}/venv/bin/python"}

    assert rebase_stored_paths(dict(record)) == record


def test_job_rows_use_the_translation():
    assert "rebase_stored_paths" in inspect.getsource(DurableJobStore._row_to_dict)
