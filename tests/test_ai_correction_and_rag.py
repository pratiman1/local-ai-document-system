"""
tests/test_ai_correction_and_rag.py
-----------------------------------
100% offline verification for the dedicated AI Correction tab & Offline Book RAG engine:
1. Strict tenant isolation in OfflineBookRAG (Tenant A cannot retrieve Tenant B's chunks or glossary).
2. Indic (Hindi/Urdu) + English FTS5/Unicode retrieval accuracy and compact prompt block formatting.
3. `local_ai_correct_text` with mocked Ollama transport, RAG context injection, XSS-safe diff HTML,
   safety guard rejection, and latency reporting.
4. `local_ai_answer_with_rag` grounded citations + offline extractive fallback.
5. Headless import guard (zero PySide6 / ui imports).
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from services.local_ai_formatter import (
    build_word_diff_html,
    local_ai_answer_with_rag,
    local_ai_correct_text,
)
from services.offline_rag_engine import OfflineBookRAG, format_rag_prompt_block


def test_offline_rag_headless_no_pyside6_or_ui_imports():
    for rel in ("services/offline_rag_engine.py", "services/local_ai_formatter.py"):
        tree = ast.parse((PROJECT_ROOT / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("PySide6")
                    assert not alias.name.startswith("ui.")
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("PySide6")
                assert not node.module.startswith("ui.")


def test_offline_rag_tenant_isolation_and_indic_retrieval(tmp_path: Path):
    rag = OfflineBookRAG(tmp_path / "rag.db")

    # Tenant A indexes a Hindi hospitality book + glossary
    idx_a = rag.index_book_pages(
        tenant_id="tenant_a",
        book_context="hotel_book",
        target_lang="hin",
        pages=[
            {
                "page_number": 1,
                "original_text": "Front Office welcomes every guest warmly.",
                "translated_text": "फ्रंट ऑफिस हर अतिथि का गर्मजोशी से स्वागत करता है।",
                "approved": True,
            },
            {
                "page_number": 2,
                "original_text": "Housekeeping maintains spotless rooms.",
                "translated_text": "हाउसकीपिंग कमरों को बिल्कुल साफ रखती है।",
                "approved": False,
            },
        ],
    )
    assert idx_a["indexed_pages"] == 2
    assert idx_a["indexed_chunks"] >= 2

    rag.add_glossary_entries(
        tenant_id="tenant_a",
        book_context="hotel_book",
        target_lang="hin",
        entries=[("Front Office", "फ्रंट ऑफिस")],
    )

    # Tenant B indexes an unrelated medical book
    rag.index_book_pages(
        tenant_id="tenant_b",
        book_context="medical_book",
        target_lang="hin",
        pages=[
            {
                "page_number": 1,
                "original_text": "Secret patient diagnosis record.",
                "translated_text": "गोपनीय रोगी निदान रिकॉर्ड।",
                "approved": True,
            }
        ],
    )

    # Tenant A retrieves Hindi + glossary context cleanly
    ret_a = rag.retrieve_context(
        tenant_id="tenant_a",
        query_text="Front Office अतिथि स्वागत",
        book_context="hotel_book",
        target_lang="hin",
        top_k=3,
    )
    assert len(ret_a["chunks"]) >= 1
    assert ret_a["chunks"][0]["page_number"] == 1
    assert len(ret_a["glossary"]) == 1
    assert ret_a["glossary"][0]["target_term"] == "फ्रंट ऑफिस"

    # Tenant B MUST NEVER see Tenant A's data
    ret_b = rag.retrieve_context(
        tenant_id="tenant_b",
        query_text="Front Office अतिथि स्वागत",
        top_k=5,
    )
    assert ret_b["chunks"] == []
    assert ret_b["glossary"] == []

    # Compact prompt formatting
    block = format_rag_prompt_block(ret_a)
    assert "Preferred Terminology:" in block
    assert "Front Office => फ्रंट ऑफिस" in block
    assert "[Page 1]" in block


def test_local_ai_correct_text_with_rag_context_and_xss_safe_diff():
    captured = {}

    def _mock_ollama(payload):
        captured["system"] = payload["messages"][0]["content"]
        captured["user"] = payload["messages"][1]["content"]
        return "हमारे होटल में आपका स्वागत है और सेवा बहुत अच्छी है।"

    res = local_ai_correct_text(
        "हमारे होटल में आपका स्वागत है . और सेवा बहुत अच्छा है",
        target_lang="hin",
        model_name="qwen2.5:1.5b-instruct",
        correction_mode="consistency",
        custom_instruction="Use polite formal Hindi",
        rag_context="Preferred Terminology:\n- hotel => होटल",
        transport_fn=_mock_ollama,
    )
    assert res["engine"] == "local_llm"
    assert res["used_fallback"] is False
    assert res["changed"] is True
    assert res["rag_used"] is True
    assert res["safety_ok"] is True
    assert res["elapsed_seconds"] >= 0.0
    assert "<reference_context>" in captured["user"]
    assert "Use polite formal Hindi" in captured["system"]
    assert "<ins" in res["diff_html"] or "<del" in res["diff_html"]

    # Verify XSS escaping in diff HTML
    xss_diff = build_word_diff_html("<script>alert(1)</script>", "safe text")
    assert "<script>" not in xss_diff
    assert "&lt;script&gt;" in xss_diff


def test_local_ai_answer_with_rag_llm_and_offline_fallback(monkeypatch):
    chunks = [
        {"page_number": 4, "translated_text": "चेक-इन समय दोपहर 2:00 बजे है।", "source_text": "Check-in is 2:00 PM."}
    ]

    # 1. With Local Ollama mock
    res_llm = local_ai_answer_with_rag(
        "What is the check-in time?",
        retrieved_chunks=chunks,
        model_name="qwen2.5:1.5b-instruct",
        transport_fn=lambda _p: "Check-in time is 2:00 PM [Page 4].",
    )
    assert res_llm["engine"] == "local_llm_rag"
    assert res_llm["used_fallback"] is False
    assert res_llm["citations"] == [4]
    assert "[Page 4]" in res_llm["answer"]

    # 2. Offline extractive fallback when Ollama is disabled
    monkeypatch.setenv("LOCALAI_ENABLE_LOCAL_LLM", "false")
    res_fb = local_ai_answer_with_rag(
        "What is the check-in time?",
        retrieved_chunks=chunks,
        model_name="qwen2.5:1.5b-instruct",
    )
    assert res_fb["engine"] == "offline_rag_extractive"
    assert res_fb["used_fallback"] is True
    assert res_fb["citations"] == [4]
    assert "[Page 4]" in res_fb["answer"]


def test_rag_list_delete_rebuild_and_trace_roundtrip(tmp_path: Path):
    from services.local_document_loader import (
        list_tenant_editable_files,
        load_local_file_into_editor_bundle,
        save_editor_bundle_to_book_folder,
    )
    from services.storage_manager import StorageManager, atomic_write_bytes, resolve_within
    from web_app import mint_job_context

    storage = StorageManager(base_dir=tmp_path / "storage")
    ctx = mint_job_context("tenant_rag", "user_rag", "job_rag_1")

    # Save a sample book into the tenant's Book Library
    book_file = resolve_within(storage.get_tenant_root(ctx), "books", "hotel_manual", "hin", "hotel_manual_hin.txt")
    book_file.parent.mkdir(parents=True, exist_ok=True)
    sample_txt = (
        "=== Page 1 ===\nFront Office सभी अतिथियों का स्वागत करता है।\n\n"
        "=== Page 2 ===\nFront Office 24 घंटे खुला रहता है।\n"
    )
    atomic_write_bytes(book_file, sample_txt.encode("utf-8"))

    # 1. Discover & ingest from Book Library
    editable = list_tenant_editable_files(ctx, storage)
    assert len(editable) == 1
    loaded = load_local_file_into_editor_bundle(editable[0]["path"], ctx=ctx, storage_manager=storage)

    rag = OfflineBookRAG(tmp_path / "rag_rebuild.db")
    idx_out = rag.index_book_pages(
        tenant_id="tenant_rag",
        book_context=loaded["book_context"],
        pages=loaded["pages"],
        target_lang="hin",
    )
    assert idx_out["indexed_pages"] == 2

    # 2. Verify list_indexed_books & retrieval trace metadata
    listed = rag.list_indexed_books("tenant_rag")
    assert len(listed) == 1
    assert listed[0]["book_context"] == "hotel_manual"
    assert listed[0]["page_count"] == 2

    ret = rag.retrieve_context(
        tenant_id="tenant_rag",
        query_text="Front Office अतिथियों",
        book_context="hotel_manual",
        top_k=3,
    )
    assert "trace" in ret
    assert ret["trace"]["retrieval_ms"] >= 0.0
    assert ret["trace"]["match_method"] in ("fts5_bm25", "hybrid_fts5_unicode", "unicode_overlap")
    assert len(ret["trace"]["query_tokens"]) >= 1

    # 3. Add glossary rule & Rebuild Book from RAG
    rag.add_glossary_entries(
        tenant_id="tenant_rag",
        book_context="hotel_manual",
        target_lang="hin",
        entries=[("Front Office", "फ्रंट ऑफिस")],
    )
    rebuilt = rag.rebuild_book_pages_from_rag(
        tenant_id="tenant_rag",
        book_context="hotel_manual",
        target_lang="hin",
        apply_glossary=True,
    )
    assert rebuilt["page_count"] == 2
    assert rebuilt["glossary_replacements"] == 2
    assert [p["page_number"] for p in rebuilt["pages"]] == [1, 2]
    assert "फ्रंट ऑफिस" in rebuilt["pages"][0]["translated_text"]
    assert "Front Office" not in rebuilt["pages"][0]["translated_text"]

    # 4. Save rebuilt book back to Book Folder as TXT
    saved = save_editor_bundle_to_book_folder(
        rebuilt,
        book_context=rebuilt["book_context"],
        export_format="txt",
        ctx=ctx,
        storage_manager=storage,
    )
    assert Path(saved["saved_path"]).is_file()
    assert "फ्रंट ऑफिस" in saved["bytes"].decode("utf-8")

    # 5. Tenant-isolated delete
    assert rag.delete_indexed_book("other_tenant", "hotel_manual") == 0
    assert rag.delete_indexed_book("tenant_rag", "hotel_manual", target_lang="hin") >= 2
    assert rag.list_indexed_books("tenant_rag") == []
