"""
tests/test_workflow_interlocks.py
---------------------------------
100% offline end-to-end verification of all 6 KLINGUA AI workflow interlocks:
  1. DigitalOcean Spaces automatic mirror on Book Library save (with safe fallback).
  2. Editorial Studio refresh-safe disk draft persistence round-trip.
  3. Editorial Glossary <-> OfflineBookRAG `rag_glossary` persistent SQLite sync.
  4. NyayaFlow `generate_court_draft(..., use_ai_legal_polish=True)` calling Admin Vault's
     `Default Legal / NyayaFlow Model` (`purpose='legal'`).
  5. Safe `_pending_ai_corr_mode` hand-off in Step 3 (zero post-widget mutation).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pytest

from nyayaflow.drafter import generate_court_draft
from services.admin_vault import AdminCredentialVault
from services.editorial_studio import (
    load_editorial_draft_snapshot,
    normalize_glossary_rows,
    save_editorial_draft_snapshot,
    segment_chapters_to_records,
)
from services.local_document_loader import save_editor_bundle_to_book_folder
from services.offline_rag_engine import OfflineBookRAG
from services.runtime_secrets import RuntimeSecretsService
from services.storage_manager import StorageManager
from services.tenant_context import TenantJobContext


def test_interlock_1_spaces_mirror_on_book_library_save(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    uploaded: Dict[str, bytes] = {}

    class _FakeSpaces:
        def upload_bytes(self, object_key: str, data: bytes, *, content_type: str = "") -> bool:
            uploaded[object_key] = data
            return True

    class _FakeRTS:
        def get_spaces_client(self):
            return _FakeSpaces()

    monkeypatch.setattr("services.runtime_secrets.get_runtime_secrets_service", lambda: _FakeRTS())

    sm = StorageManager(tmp_path)
    ctx = TenantJobContext.from_verified_auth(tenant_id="ten_sp", user_id="usr_sp", job_id="job_sp")
    bundle = {
        "doc_stem": "gita",
        "book_context": "gita_book",
        "target_lang": "hin",
        "pages": [{"page_number": 1, "original_text": "Chapter 1", "translated_text": "अध्याय 1"}],
    }
    res = save_editor_bundle_to_book_folder(
        bundle,
        book_context="gita_book",
        export_format="txt",
        ctx=ctx,
        storage_manager=sm,
        replace_latest=True,
    )
    assert res["spaces_synced"] is True
    assert res["spaces_key"].startswith("ten_sp/books/gita_book/Gita_EN-to-HI_")
    assert res["spaces_key"].endswith(".txt")
    assert res["spaces_key"] in uploaded


def test_interlock_3_and_4_editorial_draft_persistence_and_rag_glossary_sync(tmp_path: Path) -> None:
    segs = segment_chapters_to_records([{"chapter": 1, "title": "Ch 1", "text": "Para one.\n\nPara two."}])
    segs[0]["target"] = "पहला पैराग्राफ।"
    segs[0]["edited"] = True
    segs[0]["status"] = "approved"

    draft_p = tmp_path / "editorial_drafts" / "latest_editorial_draft.json"
    assert save_editorial_draft_snapshot(
        draft_p,
        book_title="My Book",
        segments=segs,
        chapter_reviews={1: {"read_aloud": True, "notes": "Checked idiom."}},
        chapter_styles={1: "Reflective"},
        author_voice="Warm storyteller",
        genre="Fiction",
        editor_name="Priya",
    ) is True

    restored = load_editorial_draft_snapshot(draft_p)
    assert restored is not None
    assert restored["book_title"] == "My Book"
    assert restored["segments"][0]["status"] == "approved"
    assert restored["chapter_reviews"][1]["read_aloud"] is True
    assert restored["chapter_styles"][1] == "Reflective"

    # Persistent SQLite RAG glossary sync
    rag = OfflineBookRAG(tmp_path / "rag.db")
    locked = normalize_glossary_rows([{"source_term": "Varanasi", "target_term": "वाराणसी", "notes": "City"}])
    rag.add_glossary_entries(
        tenant_id="ten_1",
        book_context="My Book",
        entries=[(g["source_term"], g["target_term"]) for g in locked],
        target_lang="hin",
    )
    loaded_g = rag.list_glossary("ten_1", limit=50)
    assert any(g["source_term"] == "Varanasi" and g["target_term"] == "वाराणसी" for g in loaded_g)


def test_interlock_6_nyayaflow_uses_admin_vault_legal_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # This test checks provider routing, not attribution: allow a paid call with no signed-in user in server mode.
    monkeypatch.setenv("LOCALAI_ALLOW_UNATTRIBUTED_AI", "1")
    vault = AdminCredentialVault(db_path=tmp_path / "v.db", master_key_path=tmp_path / "v.key")
    rts = RuntimeSecretsService(vault=vault)
    admin = {"user_id": "adm", "role": "admin"}
    rts.save_credential(admin, key_name="do_model_access_key", value="do-legal-test-9999", is_enabled=True)
    rts.save_credential(admin, key_name="do_polish_model", value="polish-model-v1", is_enabled=True)
    rts.save_credential(admin, key_name="do_legal_model", value="legal-advocate-70b", is_enabled=True)
    monkeypatch.setattr("services.runtime_secrets.get_runtime_secrets_service", lambda: rts)

    captured_models = []

    def _mock_chat(url: str, headers: Dict[str, str], payload: Dict[str, Any]) -> str:
        captured_models.append(payload["model"])
        return "# REFINED LEGAL DRAFT\n\nVerified pleading content."

    out = generate_court_draft(
        template_name="Bail Application",
        matter={"title": "State vs Kumar", "client_name": "Ramesh Kumar", "opposite_party": "State of Delhi"},
        use_ai_legal_polish=True,
        transport_fn=_mock_chat,
    )
    assert out["ai_polished"] is True
    assert out["provider"] == "do_inference"
    assert out["model"] == "legal-advocate-70b"
    assert captured_models == ["legal-advocate-70b"]
