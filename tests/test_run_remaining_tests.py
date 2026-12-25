"""Test files that ci.yml does not name run by default; leaving one out needs a reason."""

import pytest

from scripts.run_remaining_tests import EXCLUSIONS, read_exclusions, remaining_files


def test_only_named_and_excluded_files_are_left_out():
    workflow = "pytest -q \\\n  tests/test_a.py \\\n  tests/test_long_name.py"
    files = ["tests/test_new.py", "tests/test_a.py", "tests/test_name.py", "tests/test_gpu.py"]
    assert remaining_files(files, workflow, {"tests/test_gpu.py": "needs a GPU"}) == ["tests/test_name.py", "tests/test_new.py"]


def test_an_exclusion_needs_a_reason():
    assert read_exclusions("# note\n\ntests/a.py::test_x[1]  # needs torch\n") == {"tests/a.py::test_x[1]": "needs torch"}
    with pytest.raises(ValueError):
        read_exclusions("tests/a.py\n")
    assert read_exclusions(EXCLUSIONS.read_text(encoding="utf-8"))
