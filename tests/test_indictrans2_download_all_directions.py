"""
Admin "Download" for IndicTrans2 models only fetched the `en-indic` folder (default direction), so the
1B model looked downloaded while Hindi->Bengali (indic-indic) and Hindi->English (indic-en) jobs were
blocked as "Not Installed on Disk". `direction="all"` must fetch all three folders.
"""

from __future__ import annotations

import ast
from pathlib import Path

from services.translation_models import download_model_to_disk

ROOT = Path(__file__).resolve().parents[1]


def _fake_hf(repo_id: str, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "model.safetensors").write_bytes(b"w")
    (dest / "config.json").write_text("{}")
    (dest / "tokenizer_config.json").write_text("{}")
    return dest


def test_download_all_fetches_every_indictrans2_direction(tmp_path):
    seen = []

    def _hf(repo_id, dest):
        seen.append(repo_id)
        return _fake_hf(repo_id, dest)

    res = download_model_to_disk(
        "indictrans2_1b", allow_download=True, direction="all", models_root=tmp_path, hf_downloader=_hf
    )
    assert set(res["directions"]) == {"en-indic", "indic-en", "indic-indic"}
    assert sorted(seen) == sorted([
        "ai4bharat/indictrans2-en-indic-1B",
        "ai4bharat/indictrans2-indic-en-1B",
        "ai4bharat/indictrans2-indic-indic-1B",
    ])
    for d in ("en-indic", "indic-en", "indic-indic"):
        assert (tmp_path / "indictrans2-1b" / d / "model.safetensors").is_file()


def test_admin_download_callers_request_all_directions():
    for rel in ("web_app.py", "services/translation_models.py"):
        tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
        for n in ast.walk(tree):
            if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "download_model_to_disk":
                kw = {k.arg: k.value for k in n.keywords}
                if "direction" in kw and isinstance(kw["direction"], ast.Name):
                    continue  # internal recursive per-direction call
                assert isinstance(kw.get("direction"), ast.Constant) and kw["direction"].value == "all", (
                    f"{rel}:{n.lineno} must pass direction='all'"
                )
