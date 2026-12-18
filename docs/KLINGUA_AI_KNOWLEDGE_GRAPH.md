# KLINGUA AI — Persistent Project Knowledge Graph & Architectural Memory

> **Last Updated:** 2026-12-18  
> **Brand:** KLINGUA AI (`Local_AI_Document_System`)  
> **Branch / Remote:** `pdf-export-fix_2` → `https://github.com/pratiman1/local-ai-document-system.git`  
> **Latest Synced Commit:** `592d1ab`  
> **Production GPU Droplet (Active):** `root@snapshots-gpu-h100x1-80gb-nyc2` (`162.243.68.117`, DO `nyc2`) · **1× NVIDIA H100 80 GB HBM3 VRAM · 20 vCPU · 240 GB RAM · 720 GB NVMe Boot + 5 TB NVMe Scratch** (`CUDA 13.0`, `PyTorch 2.15.0+cu132`) · Path `/root/local-ai-document-system` · Service `scripts/localai-streamlit-gpu.service` → `systemctl restart localai-streamlit` · UI `http://162.243.68.117:8501`  
> **Previous CPU VPS (Retired):** `root@Booker` (`168.144.24.182`)

---

## 1. North Star & Non-Negotiable Invariants

1. **Core Mission:** Offline-first + DigitalOcean AI–accelerated, multi-tenant, multilingual document/book translation, human-grade editorial polishing, and legal practice platform (**NyayaFlow AI**) preserving 100% layout, pictures, tables, banners, and formulas across 22 Indian languages + English + Urdu/Arabic.
2. **Desktop App Preservation:** **NEVER** modify `main.py` or `ui/*`. Keep `web_app.py`, `services/`, `exporters/`, `ocr/`, `translation/`, `extractors/`, and `nyayaflow/` **100% free** of `PySide6` and `ui/` imports (enforced by AST headless guard tests).
3. **Zero Extra VPS Dependencies:** Only stdlib + `pymupdf` (`fitz`), `streamlit`, `PIL`, `requests`, `urllib3` are guaranteed in `./venv`. Do **NOT** require `cryptography`, `boto3`, `python-docx`, `openpyxl`, `ebooklib`, `FAISS`, `Chroma`, or `sentence-transformers`.
4. **H100 80GB GPU Droplet Config (`162.243.68.117` — 1× H100 80 GB VRAM, 20 vCPU, 240 GB RAM, 720 GB NVMe Boot + 5 TB NVMe Scratch — `scripts/localai-streamlit-gpu.service`):** `LOCALAI_DEVICE=cuda`, `LOCALAI_MAX_CONCURRENT_JOBS=3`, `LOCALAI_INDICTRANS_BATCH_SIZE=32`, `LOCALAI_INDICTRANS_NUM_BEAMS=4`, `LOCALAI_ELASTIC_ENABLED=true`, `LOCALAI_LOCAL_LLM_TIMEOUT=120`, `TOKENIZERS_PARALLELISM=false`. *(CPU-only VPS fallback remains in `scripts/localai-streamlit.service` with `LOCALAI_MAX_CONCURRENT_JOBS=1`.)*
5. **Security & Isolation:**
   - Loopback-only SSRF guards (`127.0.0.1`, `localhost`, `::1`) for Ollama & IndicTrans2 bridge.
   - Strict tenant isolation via `TenantJobContext`, `tenant_job_scope`, `StorageManager.verify_path_ownership`, `resolve_within`.
   - Zero plaintext secrets in UI responses, logs, or SQLite (Admin Vault uses authenticated encryption + `0600` master key + write-only masked previews).
   - Never expose raw Python tracebacks in UI (`sanitize_error_message`).
6. **Streamlit Widget-Key & Tab-Order Invariants (CRITICAL — Prevents `StreamlitAPIException`):**
   - **Tab execution order in `web_app.py`:** `gov` → `nyayaflow` → `ai_corr` → `word` → `translate` → `books` → `history`.
   - **NEVER** assign `st.session_state["<widget_key>"]` *after* a widget with that key has already rendered in the same rerun. Always queue `_pending_*` keys (e.g., `_pending_ai_corr_mode`, `_pending_studio_source_mode`, `_pending_sync_*`) and consume them *before* widget instantiation on the next rerun.
   - For SQLite-backed `st.toggle(key=...)`, sync from DB *before* `st.toggle(...)` and persist via `on_change` callbacks.
   - Always give every `st.button`, `st.selectbox`, `st.checkbox`, `st.text_area`, and `st.download_button` a unique `key=`.

---

## 2. System Architecture & Module Knowledge Graph

```mermaid
flowchart TD
    UI["web_app.py (KLINGUA AI Streamlit App)"]

    subgraph CorePipeline["1. Translation & Durable Background Engine"]
        TP["translation/translation_pipeline.py"]
        TM["services/translation_models.py"]
        BJR["services/background_job_runner.py"]
        DJS["services/durable_job_store.py (SQLite WAL)"]
        JC["services/job_coordinator.py"]
    end

    subgraph ExportViewer["2. Universal Exact-Fidelity Exporters & Viewer"]
        UEE["exporters/universal_exact_exporter.py"]
        FW["exporters/format_writers.py (PDF/DOCX/XLSX/HTML/TXT/MD)"]
        EP3["exporters/epub3_exporter.py (IDPF EPUB 3 + Noto)"]
        LM["exporters/layout_math.py (HarfBuzz + Text-Only Redaction)"]
        OV["services/output_viewer.py (Lazy 1-Page PNG/OOXML/HTML)"]
    end

    subgraph AIAndEditorial["3. DigitalOcean AI, Editorial Studio & Benchmarks"]
        RTS["services/runtime_secrets.py (DO Inference -> Ollama -> Fallback)"]
        AV["services/admin_vault.py (Encrypted Zero-SSH Vault)"]
        AUL["services/ai_usage_ledger.py (Cost Consent + RBAC Budgets)"]
        LAF["services/local_ai_formatter.py (4-Step Book Pipeline + RAG Q&A)"]
        ES["services/editorial_studio.py (6-Stage State Machine + Opportunities)"]
        ESU["services/editorial_studio_ui.py (DO Command Bar + Viewer)"]
        BQB["services/book_quality_benchmark.py (5 Pillars + AI Critic Gate)"]
        OA["services/originality_audit.py (Burstiness + MT Calques + N-Gram)"]
        RAG["services/offline_rag_engine.py (SQLite FTS5 + Glossary)"]
    end

    subgraph LibraryAndLineage["4. Book Library, Lineage & Cloud Sync"]
        BMS["services/book_metadata_scanner.py (Pre-Save SHA256 + Metadata)"]
        BLS["services/book_lineage_store.py (Source <-> Translated Tree)"]
        LDL["services/local_document_loader.py (Replace-Latest + Dedup)"]
        SP["services/spaces_storage.py (DigitalOcean Spaces S3 Mirror)"]
    end

    subgraph AdminAndLegal["5. Admin Governance, Self-Healing & NyayaFlow AI"]
        ADB["services/auth_db.py (Users, Sessions, RBAC, Module Flags)"]
        SH["services/self_healer.py (Targeted Repair + Actions Log)"]
        AVU["services/admin_vault_ui.py"]
        ABU["services/admin_ai_budget_ui.py (Daily/Monthly Cost + Budgets)"]
        AL["services/admin_logs.py (Unified Log Center)"]
        NF["nyayaflow/* (Admin-Toggleable Solo Advocate Suite)"]
    end

    UI --> CorePipeline
    UI --> ExportViewer
    UI --> AIAndEditorial
    UI --> LibraryAndLineage
    UI --> AdminAndLegal
    RTS --> AV
    RTS --> AUL
    ESU --> ES
    ESU --> BQB
    ESU --> RTS
    ESU --> OV
    LDL --> BLS
    LDL --> SP
    BJR --> DJS
```

---

## 3. SQLite Databases & Persistent Storage Map

| Database / Store | Location | Purpose & Key Tables |
|---|---|---|
| **Auth & Governance DB** | `storage/localai_app.db` | `users`, `sessions` (SHA-256 token digests), `system_settings` (**canonical singleton wide-row `id = 1`**), `system_module_config` (`nyayaflow_ai` ON/OFF), `audit_log` (metadata-only). |
| **Admin Credential Vault** | `storage/admin_vault.db` + `.vault_master.key` (`0600`) | Encrypted Zero-SSH credentials: `do_model_access_key`, `do_polish_model`, `do_legal_model`, `do_spaces_*`, `ollama_host_url`, `huggingface_token`, `provider_priority`. |
| **AI Usage & RBAC Budgets** | `storage/ai_usage_ledger.db` | `ai_usage_log` (user, role, provider, model, action, book, tokens, USD cost, consent), `user_ai_budgets` (per-user monthly USD cap + `allow_paid_do_ai`), `global_ai_budget_policy` (singleton `id = 1`). |
| **Durable Background Jobs** | `storage/durable_jobs.db` | Session-independent `background_jobs` + `job_events` with atomic page checkpoints and re-login rehydration. |
| **Book Lineage & Deduplication** | Per-tenant `book_lineage.db` | Strict `source_books` (SHA-256) ↔ `translated_books` lineage, metadata scan results, and duplicate prevention. |
| **Offline Book RAG & Glossary** | Per-tenant `rag/knowledge_index.db` | SQLite WAL + FTS5 indexed book chunks + `rag_glossary` synced bidirectionally with Editorial Studio. |
| **Editorial Refresh-Safe Draft** | Per-tenant `editorial_drafts/latest_editorial_draft.json` | Atomic JSON snapshot preserving Editorial Studio segments, chapter reviews, voice & genre across browser F5 refreshes. |

---

## 4. Key User Journeys & Quality Gates

1. **Translate & Convert → Page Editing Studio:**
   - Upload scans metadata & checks SHA-256 duplicate in Book Library before saving under Source Book lineage.
   - Durable background worker runs uninterrupted across logout/browser close and rehydrates live progress on re-login.
   - **Guided AI Book Enhancement Studio** runs 4 sequential AI passes (`1. Correct Translation` → `2. 100% Grammar` → `3. Input Alignment` → `4. Human-Grade Polish`) + automatic **Deliverable Benchmark (`>= 85/100`) & AI Critic Gate** before unlocking the **Format-Selectable Final Output Viewer** (`PDF`, `DOCX`, `HTML`, `XLSX`, `TXT`, `MD`).
2. **🤖 AI Correction & Editorial Studio (DigitalOcean AI–First):**
   - Top **DigitalOcean AI Command Bar** auto-discovers live `/v1/models`, self-heals `HTTP 404` model slugs, shows live **User Monthly Budget Meter**, and enforces **Pre-Execution Cost Consent** before paid DO AI calls.
   - **Deterministic 6-Stage Pipeline:** `1. Book & DO AI Setup` → `2. DO AI Correction` → `3. Glossary & RAG` → `4. Review & Chances to Improve` → `5. System Benchmark Target vs. Book` → `6. Universal Output Viewer (PDF / EPUB 3 / Bilingual EPUB / DOCX / HTML5 / XLSX) & Publish to Library`.
3. **📚 Local Book Library:**
   - Tree View (`Source Book → Converted Documents & Status`), guided **Next Action** button per book, strict download gate until proofreading/benchmark completes, Replace-Latest + 1-click Deduplicate, and optional DigitalOcean Spaces sync.
4. **🛡️ Admin Governance:**
   - **Cloud & AI Access Keys Vault** (Zero-SSH), **AI Cost Analytics (Today & Month) & RBAC Per-User Monthly Budgets**, **NyayaFlow AI Master ON/OFF Toggle**, **Global PII Redaction Toggle**, **Unified Log Center**, **Self-Healing Control Center**, and **Ubuntu DigitalOcean Cloud Orchestrator**.

---

## 5. Offline Verification Suite & Deployment Commands

### Fast Local Verification (Mac — 100% Offline)
```bash
cd /Users/apple/.gemini/antigravity/scratch/Local_AI_Document_System
./venv/bin/python -m pytest -q \
  tests/test_ai_usage_and_rbac_budgets.py \
  tests/test_editorial_do_pipeline.py \
  tests/test_editorial_book_studio.py \
  tests/test_book_quality_benchmark.py \
  tests/test_book_lineage.py \
  tests/test_book_library_dedup.py \
  tests/test_admin_vault_and_ai_polish.py \
  tests/test_workflow_interlocks.py \
  tests/test_durable_background_jobs.py \
  tests/test_naturalness_logs_and_pii.py \
  tests/test_production_hardening_audit.py
```

### Production GPU Droplet Deploy (`root@162.243.68.117` — NVIDIA H100 80GB HBM3)
```bash
cd /root/local-ai-document-system && git pull origin pdf-export-fix_2 && cp /root/local-ai-document-system/scripts/localai-streamlit-gpu.service /etc/systemd/system/localai-streamlit.service && systemctl daemon-reload && systemctl restart localai-streamlit && systemctl is-active localai-streamlit
```
