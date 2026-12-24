"""The GPU worker is sent only the code it can import."""
import ast
import io
import tarfile
from pathlib import Path

from services.fleet_code_deployer import build_release_tarball_bytes, should_include_in_bundle

REPO = Path(__file__).resolve().parents[1]


def _bundle(root=REPO, role="ephemeral_gpu_worker"):
    raw, meta = build_release_tarball_bytes(repo_root=root, role=role, git_sha="abcdef1")
    return raw, set(meta["files"])


def test_every_local_import_in_the_bundle_is_also_in_the_bundle(tmp_path):
    raw, files = _bundle()
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
        tf.extractall(tmp_path, filter="data")
    missing = set()
    for rel in (f for f in files if f.endswith(".py")):
        for node in ast.walk(ast.parse((tmp_path / rel).read_text(encoding="utf-8-sig"))):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                names = [node.module] + [f"{node.module}.{a.name}" for a in node.names]
            for name in names:
                target = name.replace(".", "/") + ".py"
                if (REPO / target).is_file() and target not in files and should_include_in_bundle(target, role="ephemeral_gpu_worker"):
                    missing.add((rel, target))
    assert not missing


def test_worker_bundle_keeps_its_data_and_drops_unused_code():
    _, files = _bundle()
    assert {"scripts/run_gpu_worker.py", "glossaries/hin.json"} <= files
    assert not any(f.startswith(".git") or f.endswith(".md") for f in files)
    assert "services/fleet_code_deployer.py" not in files
    assert "services/nyayaflow_fleet_controller.py" not in files


def test_nothing_is_dropped_without_the_entry_point(tmp_path):
    (tmp_path / "services").mkdir()
    (tmp_path / "services" / "anything.py").write_text("x = 1\n", encoding="utf-8")
    _, files = _bundle(tmp_path)
    assert "services/anything.py" in files
