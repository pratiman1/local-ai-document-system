"""
tests/test_phase16_model_selection_and_script_guard.py
------------------------------------------------------
Phase 16/17 automated verification for:
1. `verify_target_script`: rejects English/ASCII text with Hindi `।` dandas for `hin`,
   and accepts real Devanagari, Tamil, Telugu, Bengali, Malayalam, and Urdu outputs.
2. `run_translation_job`: fails loudly (`TranslationJobError`) when a translator raises
   an error OR returns untranslated English for `eng -> hin`.
3. Zero-Eager-Load & Lazy Lifecycle (`ModelMemoryManager`): `detect_and_recommend()`
   keeps `active_model_id is None`; loading one model then switching unloads the previous
   model first; `unload_active_model()` resets state to `None`.
4. Download Allowlist & Disk-Only Test (`download_model_to_disk`): rejects non-allowlisted
   IDs (`nllb-200`, arbitrary names) with `ValueError`, uses mocked downloaders (zero real
   network), keeps `active_model_id is None`, and surfaces in `SelfHealingManager`.
5. Commercial-Safe `MODEL_CATALOG` (includes `indictrans2`, `sarvam_translate`,
   `vak_translate`, `tiny_aya_ollama`; excludes `nllb-200`), SSRF guard, and zero `PySide6`/`ui.*`.
6. Headless `streamlit.testing.v1.AppTest` smoke test passes with zero uncaught exceptions.
"""

from __future__ import annotations

import builtins
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List

import pytest

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts.download_models import main as download_models_cli_main
from services.auth_db import AuthDatabase
from services.self_healer import SelfHealingManager
from services.thread_manager import ThreadMonitorRegistry
from services.translation_models import (
    MODEL_CATALOG,
    ModelMemoryManager,
    OllamaTranslator,
    OnlineAITranslator,
    build_translator_for_selection,
    download_all_missing_models_background,
    download_model_to_disk,
    list_available_translation_models,
    smoke_test_translator,
)
from translation.base_translator import TranslationError, TranslationOutput, Translator
from translation.script_guard import verify_target_script
from translation.translation_pipeline import TranslationJobError, run_translation_job


class _BaseMockTranslator(Translator):
    def __init__(self, name: str = "MockEngine") -> None:
        self._name = name
        self.unloaded = False

    def get_name(self) -> str:
        return self._name

    def is_available(self) -> bool:
        return True

    def is_pair_supported(self, source: str, target: str) -> bool:
        return True

    def supported_pairs(self) -> List[tuple[str, str]]:
        return [("eng", "hin")]

    def get_installation_instructions(self, source: str = "", target: str = "") -> str:
        return "Mock instructions"

    def unload(self) -> None:
        self.unloaded = True


class _FailingTranslator(_BaseMockTranslator):
    def translate(self, text: str, source: str, target: str, **kwargs: Any) -> TranslationOutput:
        raise RuntimeError("Missing models/indictrans2/en-indic weights")

    def translate_batch(self, texts: List[str], source: str, target: str, **kwargs: Any) -> List[TranslationOutput]:
        raise RuntimeError("Missing models/indictrans2/en-indic weights")


class _UntranslatedEnglishTranslator(_BaseMockTranslator):
    def translate(self, text: str, source: str, target: str, **kwargs: Any) -> TranslationOutput:
        return TranslationOutput(translated_text=text, source_language=source, target_language=target)

    def translate_batch(self, texts: List[str], source: str, target: str, **kwargs: Any) -> List[TranslationOutput]:
        return [
            TranslationOutput(translated_text=t, source_language=source, target_language=target)
            for t in texts
        ]


class _GoodHindiTranslator(_BaseMockTranslator):
    def translate(self, text: str, source: str, target: str, **kwargs: Any) -> TranslationOutput:
        return TranslationOutput(
            translated_text="नमस्ते, हमारे होटल में आपका स्वागत है।",
            source_language=source,
            target_language=target,
        )


# ---------------------------------------------------------------------------
# 1. Target-Script Verification Guard Test
# ---------------------------------------------------------------------------

def test_01_verify_target_script_rejects_english_with_danda_and_accepts_scripts() -> None:
    bad_danda = verify_target_script(
        "Hello, welcome to our hotel. We hope you enjoy your stay.",
        "Hello, welcome to our hotel। We hope you enjoy your stay।",
        "eng",
        "hin",
    )
    assert bad_danda["ok"] is False
    assert bad_danda["target_letter_count"] == 0
    assert bad_danda["target_letter_ratio"] == 0.0
    assert "Devanagari" in bad_danda["reason"]

    samples = [
        ("hin", "नमस्ते, हमारे होटल में आपका स्वागत है।"),
        ("tam", "வணக்கம், எங்கள் ஹோட்டலுக்கு வரவேற்கிறோம்."),
        ("tel", "నమస్కారం, మా హోటల్‌కు స్వాగతం."),
        ("ben", "নমস্কার, আমাদের হোটেলে আপনাকে স্বাগতম।"),
        ("mal", "നമസ്കാരം, ഞങ്ങളുടെ ഹോട്ടലിലേക്ക് സ്വാഗതം."),
        ("urd", "سلام، ہمارے ہوٹل میں خوش آمدید۔"),
    ]
    for tgt, out in samples:
        chk = verify_target_script("Hello, welcome to our hotel.", out, "eng", tgt)
        assert chk["ok"] is True, f"Expected ok=True for {tgt}, got {chk}"


# ---------------------------------------------------------------------------
# 2. Loud Failure on Broken / Untranslated Engine in run_translation_job
# ---------------------------------------------------------------------------

def test_02_run_translation_job_fails_loudly_on_error_or_untranslated_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("APP_EXECUTION_MODE", "desktop")
    pages = [{"page_number": 1, "text": "Hello, welcome to our hotel. Enjoy your stay."}]

    with pytest.raises(TranslationJobError) as exc_a:
        run_translation_job(
            pages=pages,
            source_lang="eng",
            target_lang="hin",
            translator=_FailingTranslator("MockFailingEngine"),
            resume_from_recovery=False,
        )
    assert "Missing models/indictrans2/en-indic" in str(exc_a.value) or "Translation" in str(exc_a.value)

    with pytest.raises(TranslationJobError) as exc_b:
        run_translation_job(
            pages=pages,
            source_lang="eng",
            target_lang="hin",
            translator=_UntranslatedEnglishTranslator("MockPassthrough"),
            resume_from_recovery=False,
        )
    assert "script verification failed" in str(exc_b.value).lower()


# ---------------------------------------------------------------------------
# 3. Zero-Eager-Load & Lazy Lifecycle Test
# ---------------------------------------------------------------------------

def test_03_zero_eager_load_and_lazy_lifecycle(tmp_path: Path) -> None:
    mgr = ModelMemoryManager(models_root=tmp_path)
    assert mgr.active_model_id is None
    assert mgr.active_translator is None

    # Pure disk/metadata check MUST NOT load any model into memory
    rec = mgr.detect_and_recommend("eng", "hin", page_count=20, allow_online_ai=False, probe_ollama=False)
    assert mgr.active_model_id is None
    assert mgr.active_translator is None
    assert rec["recommended_model_id"] in MODEL_CATALOG

    created: dict[str, _GoodHindiTranslator] = {}

    def _factory(mid: str) -> Translator:
        tr = _GoodHindiTranslator(name=f"Lazy-{mid}")
        created[mid] = tr
        return tr

    # Load indictrans2 lazily
    tr1 = mgr.load_model_into_memory("indictrans2", translator_factory=_factory)
    assert mgr.active_model_id == "indictrans2"
    assert mgr.active_translator is tr1
    assert created["indictrans2"].unloaded is False

    # Switching to sarvam_translate MUST unload indictrans2 first
    tr2 = mgr.load_model_into_memory("sarvam_translate", translator_factory=_factory)
    assert created["indictrans2"].unloaded is True
    assert mgr.active_model_id == "sarvam_translate"
    assert mgr.active_translator is tr2
    assert created["sarvam_translate"].unloaded is False

    # Explicit unload resets state to None
    un_res = mgr.unload_active_model()
    assert un_res["unloaded_model_id"] == "sarvam_translate"
    assert created["sarvam_translate"].unloaded is True
    assert mgr.active_model_id is None
    assert mgr.active_translator is None


# ---------------------------------------------------------------------------
# 4. Download Allowlist & Disk-Only Test (Never Loads into RAM)
# ---------------------------------------------------------------------------

def test_04_download_allowlist_and_disk_only_behavior(tmp_path: Path) -> None:
    # Non-allowlisted IDs (including Meta NLLB-200) MUST raise ValueError
    with pytest.raises(ValueError, match="not in the commercial-safe allowlisted catalog"):
        download_model_to_disk("nllb-200", allow_download=True, models_root=tmp_path)
    with pytest.raises(ValueError, match="not in the commercial-safe allowlisted catalog"):
        download_model_to_disk("arbitrary/evil-repo", allow_download=True, models_root=tmp_path)

    # Mocked HuggingFace disk-only download (zero real network)
    mgr = ModelMemoryManager(models_root=tmp_path)
    seen_hf: list[tuple[str, Path]] = []

    def _mock_hf(repo_id: str, dest: Path) -> Path:
        seen_hf.append((repo_id, dest))
        (dest / "config.json").write_text('{"model": "mock"}', encoding="utf-8")
        return dest

    res_hf = download_model_to_disk(
        "sarvam_translate",
        allow_download=True,
        models_root=tmp_path,
        hf_downloader=_mock_hf,
    )
    assert res_hf["status"] == "downloaded_on_disk"
    assert len(seen_hf) == 1
    assert seen_hf[0][0] == "sarvamai/sarvam-translate"
    # Active memory remains empty (disk-only!)
    assert mgr.active_model_id is None

    # Mocked Ollama pull (never shell=True)
    seen_cmds: list[list[str]] = []

    def _mock_run(cmd: list[str], **kwargs: Any) -> Any:
        assert kwargs.get("shell") is not True
        seen_cmds.append(cmd)
        return SimpleNamespace(returncode=0, stdout="pulled", stderr="")

    res_ol = download_model_to_disk(
        "tiny_aya_ollama",
        allow_download=True,
        models_root=tmp_path,
        subprocess_runner=_mock_run,
    )
    assert res_ol["status"] == "downloaded_on_disk"
    assert seen_cmds == [["ollama", "pull", "tiny-aya:3.35b"]]
    assert mgr.active_model_id is None

    # SelfHealingManager exposes model disk checklist without loading weights
    healer = SelfHealingManager(base_dir=tmp_path)
    dep_report = healer.check_all_dependencies(probe_services=False)
    assert "translation_models" in dep_report
    m_ids = {m["model_id"] for m in dep_report["translation_models"]}
    assert {"indictrans2", "sarvam_translate", "vak_translate", "tiny_aya_ollama"}.issubset(m_ids)


# ---------------------------------------------------------------------------
# 5. Commercial-Safe Catalog, SSRF Guard, Smoke Test & Headless Import Guard
# ---------------------------------------------------------------------------

def test_05_commercial_safe_catalog_excludes_nllb_and_headless_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import = builtins.__import__

    def _blocked_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "PySide6" or name.startswith("PySide6.") or name == "ui" or name.startswith("ui."):
            raise ImportError(f"Blocked forbidden GUI import: {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _blocked_import)
    for rel in ("translation/script_guard.py", "services/translation_models.py"):
        src = Path(_REPO_ROOT, rel).read_text(encoding="utf-8")
        assert "import PySide6" not in src and "from PySide6" not in src
        assert "from ui." not in src and "import ui." not in src

    assert {"indictrans2", "sarvam_translate", "vak_translate", "tiny_aya_ollama"}.issubset(MODEL_CATALOG.keys())
    assert all("nllb" not in k.lower() for k in MODEL_CATALOG.keys())

    # Catalog hides online_ai when allow_online_ai=False and shows when True
    cat_off = list_available_translation_models("eng", "hin", allow_online_ai=False, models_root=tmp_path)
    assert "online_ai" not in {m["model_id"] for m in cat_off}
    cat_on = list_available_translation_models(
        "eng", "hin", allow_online_ai=True, api_key="sk-session-only", models_root=tmp_path
    )
    online_entry = next(m for m in cat_on if m["model_id"] == "online_ai")
    assert online_entry["ready"] is True

    # Ollama SSRF guard blocks non-localhost hosts
    with pytest.raises(TranslationError, match="non-localhost"):
        OllamaTranslator(model_name="tiny-aya:3.35b", base_url="http://169.254.169.254:11434")

    # Mocked Tiny Aya Ollama + smoke test
    aya_tr = build_translator_for_selection(
        "tiny_aya_ollama",
        http_post_fn=lambda _u, _p, _h, _t: {"message": {"content": "नमस्ते, हमारे होटल में आपका स्वागत है।"}},
    )
    smoke_ok = smoke_test_translator(aya_tr, "eng", "hin")
    assert smoke_ok["ok"] is True
    assert "नमस्ते" in smoke_ok["translated_text"]

    # Mocked Online AI catching untranslated English
    online_bad = build_translator_for_selection(
        "online_ai",
        provider="openai",
        api_key="sk-fake-session-only",
        http_post_fn=lambda _u, _p, _h, _t: {
            "choices": [{"message": {"content": "Hello, welcome to our hotel."}}]
        },
    )
    assert isinstance(online_bad, OnlineAITranslator)
    smoke_bad = smoke_test_translator(online_bad, "eng", "hin")
    assert smoke_bad["ok"] is False
    assert "Devanagari" in smoke_bad["error"]


# ---------------------------------------------------------------------------
# 6. Headless Streamlit AppTest Smoke Test
# ---------------------------------------------------------------------------

def test_06_streamlit_smoke_test_with_model_selector(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from streamlit.testing.v1 import AppTest

    db_path = tmp_path / "p17_smoke.sqlite3"
    storage_root = tmp_path / "p17_storage"
    monkeypatch.setenv("LOCALAI_AUTH_DB_PATH", str(db_path))
    monkeypatch.setenv("LOCALAI_STORAGE_ROOT", str(storage_root))
    monkeypatch.setenv("LOCALAI_AUTO_INSTALL_DEPS", "0")

    auth_db = AuthDatabase(db_path)
    user = auth_db.register_user(
        username="p17admin",
        email="p17admin@example.com",
        password="StrongPass!2026",
    )
    token = auth_db.create_session(user)

    at = AppTest.from_file(str(Path(_REPO_ROOT, "web_app.py")), default_timeout=25)
    at.session_state["auth_session_token"] = token
    at.run()
    assert not at.exception, f"Uncaught exception on Phase 17 logged-in render: {at.exception}"
    for err_el in at.error:
        assert "Error ID:" not in str(err_el.value), f"Error boundary tripped: {err_el.value}"


# ---------------------------------------------------------------------------
# 7. Non-Blocking Background Auto-Download, HF_TOKEN 401/403 & CLI Helper
# ---------------------------------------------------------------------------

def test_07_background_auto_download_hf_token_and_cli(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. Background auto-download with ThreadMonitorRegistry + gated 401 continuation
    registry = ThreadMonitorRegistry()
    mgr = ModelMemoryManager(models_root=tmp_path)

    def _mock_hf_with_gated(repo_id: str, dest: Path) -> Path:
        if "sarvam" in repo_id:
            raise RuntimeError("401 Unauthorized: gated repository requires HF_TOKEN")
        (dest / "config.json").write_text('{"ok": true}', encoding="utf-8")
        return dest

    bg = download_all_missing_models_background(
        models_root=tmp_path,
        model_ids=["sarvam_translate", "vak_translate"],
        thread_registry=registry,
        hf_downloader=_mock_hf_with_gated,
    )
    assert bg["started"] is True
    assert bg["thread_id"] is not None
    assert bg["thread"] is not None
    bg["thread"].join(timeout=5.0)

    by_mid = {r["model_id"]: r for r in bg["results"]}
    assert by_mid["sarvam_translate"]["status"] == "requires_hf_token"
    assert "Requires HF_TOKEN" in by_mid["sarvam_translate"]["message"]
    assert by_mid["vak_translate"]["status"] == "downloaded_on_disk"
    # Zero models loaded into memory during background download
    assert mgr.active_model_id is None

    # ThreadMonitorRegistry recorded completion cleanly
    threads = registry.list_threads(tenant_id="system")
    rec = next((t for t in threads if t["record_id"] == bg["thread_id"]), None)
    assert rec is not None
    assert rec["status"] == "completed"

    # 2. Standalone CLI: --status, --models, and --all (mocked, offline)
    rc_status = download_models_cli_main(["--status", "--models-root", str(tmp_path)])
    assert rc_status == 0
    out_status = capsys.readouterr().out
    assert "indictrans2" in out_status
    assert "sarvam_translate" in out_status

    seen_cli_hf: list[str] = []
    seen_cli_ol: list[list[str]] = []

    def _cli_hf(repo_id: str, dest: Path) -> Path:
        seen_cli_hf.append(repo_id)
        (dest / "config.json").write_text("{}", encoding="utf-8")
        return dest

    def _cli_ol(cmd: list[str], **kwargs: Any) -> Any:
        assert kwargs.get("shell") is not True
        seen_cli_ol.append(cmd)
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")

    rc_models = download_models_cli_main(
        ["--models", "indictrans2", "tiny_aya_ollama", "--models-root", str(tmp_path)],
        hf_downloader=_cli_hf,
        subprocess_runner=_cli_ol,
    )
    assert rc_models == 0
    assert any("indictrans2" in r for r in seen_cli_hf)
    assert seen_cli_ol == [["ollama", "pull", "tiny-aya:3.35b"]]

    rc_all = download_models_cli_main(
        ["--all", "--models-root", str(tmp_path)],
        hf_downloader=_cli_hf,
        subprocess_runner=_cli_ol,
    )
    assert rc_all == 0
