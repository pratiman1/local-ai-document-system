# KLINGUA AI — Persistent Project Knowledge Graph & Architectural Memory

> **Last Updated:** 2026-12-28
> **Brand:** KLINGUA AI (`Local_AI_Document_System`)
> **Active Integration Branch / Remote:** `pdf-export-fix_2` → `https://github.com/pratiman1/local-ai-document-system.git`
> **Note:** `main` is significantly behind `pdf-export-fix_2`. Do not deploy from `main`; CI/CD (`ci.yml` + `cd.yml`) targets `pdf-export-fix_2`.
> **Release Model:** Versioned `releases/<sha>/` + atomic `current` symlink swap, shared `shared/{storage,models,venv}`, automatic rollback, and pre-release `tools/release_book_check.py`. See `docs/ONE_CLICK_DEPLOY.md` and `docs/CICD.md`.

---

## 1. North Star & Non-Negotiable Invariants

1. **Core Mission:** Offline-first + DigitalOcean AI–accelerated, multi-tenant, multilingual document/book translation, human-grade editorial polishing, legal practice (**NyayaFlow AI**), and optional AP/VIM invoicing (**InvoiceFlow AI**), preserving layout, pictures, tables, banners, and formulas across 22 Indian languages + English + Urdu/Arabic.
2. **Desktop App Preservation:** **NEVER** modify `main.py` or `ui/*`. Keep `web_app.py`, `web/`, `services/`, `exporters/`, `ocr/`, `translation/`, `extractors/`, `nyayaflow/`, and `invoiceflow/` **100% free** of `PySide6` and `ui/` imports (enforced by AST headless guard tests).
3. **Production Server Dependencies & Vault Security:**
   - Server mode **requires `cryptography`** (`requirements-server.txt`) for AES-256-GCM encryption in `services/admin_vault.py` (with PBKDF2 key stretching and lost-key guard). See `docs/SERVER_HARDENING.md`.
   - Core PDF/web/service paths stay lightweight (`pymupdf`, `streamlit`, `PIL`, `requests`, `urllib3`). Do **NOT** pull `PySide6`, `torch`, `FAISS`, or `Chroma` into the Node 1 web venv.
4. **3-Node Fleet Topology (Node 1 + Ephemeral H100 Node 2 + NyayaFlow Node 3):**
   - **Node 1 (Controller & Studio Hub):** Always-on CPU server running `web_app.py`, `DurableJobStore`, Pass-2 DO Serverless LLM, Book Library, publish gates, and `localai-gpu-watchdog.timer`.
   - **Node 2 (Ephemeral H100 80GB Worker):** Created per multi-page offline job from exact-name snapshot (`LOCALAI_H100_SNAPSHOT_NAME`), executes headless `scripts/run_gpu_worker.py` (Pass-1 MT only), streams SHA-256-verified handoff back to Node 1, and is unconditionally destroyed via 4-check `destroy_droplet_verified()`. Jobs `<= 2` pages bypass GPU; missing `LOCALAI_H100_SNAPSHOT_NAME` / `LOCALAI_FLEET_SSH_KEY_IDS` fail fast before job start (`ephemeral_gpu_setup_problem`).
   - **Node 3 (Dedicated NyayaFlow AI Legal Node):** Separate droplet (`NAYAY` tag), isolated data (10-page document cap), automatic Node 1 → Node 3 release sync & Admin SHA parity, **HTTPS VPC reverse proxy `/nyayaflow/`**, HMAC-SHA256 SSO handoff, and isolated cookies. Toggled ON/OFF (with OFF confirmation) from Admin Governance.
5. **Security & Isolation:**
   - All server addresses, droplet IDs, SSH key IDs, snapshot names, and VPC UUIDs are read from `/etc/localai/fleet.env` (zero hardcoded production identifiers in code/docs/tests).
   - Cookie-only session resume in server mode (`?sid=` stripped and ignored).
   - Outbound HTTP routes through `services/safe_http.py` (no blind redirect following).
   - Strict tenant isolation via `TenantJobContext`, `tenant_job_scope`, `StorageManager.verify_path_ownership`, `resolve_within`.
   - Zero plaintext secrets in UI responses, logs, or SQLite; never expose raw Python tracebacks (`sanitize_error_message`).
6. **Code Hygiene & Audit Ratchet:**
   - `services/code_self_audit.py` enforces **0 hard violations** (syntax errors, duplicate literal Streamlit widget keys, broken cross-module service calls, shadowed defs, bare `except:`, unguarded desktop imports).
   - `SILENT_EXCEPT_BUDGET_MAX = 130` (reduced from `200`; only allowed to shrink). Suppressed fallback errors route to `services/runtime_incident_store.py` (`severity="debug"` keeps harmless fallback notes apart from open incidents).
7. **Streamlit Widget-Key & Tab-Order Invariants:**
   - **NEVER** assign `st.session_state["<widget_key>"]` *after* a widget with that key has already rendered in the same rerun. Use `_pending_*` keys consumed before widget instantiation.
   - Always give every Streamlit widget a unique `key=`.

---

## 2. System Architecture & Module Knowledge Graph

```mermaid
flowchart TD
    UI["web_app.py (KLINGUA AI Streamlit Hub on Node 1)"]

    subgraph Fleet["1. 3-Node Fleet & Durable Job Engine"]
        BJR["services/background_job_runner.py"]
        DJS["services/durable_job_store.py (SQLite WAL)"]
        GEO["services/gpu_ephemeral_orchestrator.py (Node 2 H100)"]
        SMS["services/smart_model_selector.py (Virtual H100 Profile)"]
        NFC["services/nyayaflow_fleet_controller.py (Node 3 Sync + Proxy/SSO)"]
    end

    subgraph Pipeline["2. Translation, Book Bible & Publish Gates (WP1-WP3)"]
        TP["translation/translation_pipeline.py"]
        BBE["services/book_bible_engine.py (CHD-2024 + CSTT)"]
        SG["translation/script_guard.py (Strict Reader Purity)"]
        PGE["services/publish_gate_enforcer.py (G1-G10 Blocker)"]
        GJ["services/gate_jobs.py (Async Gate Subprocess)"]
        PG["tools/publish_gate/ (G1-G11 Harness)"]
    end

    subgraph ExportViewer["3. Exact-Fidelity Exporters & Viewer"]
        UEE["exporters/universal_exact_exporter.py (Single Rebuild Door)"]
        LM["exporters/layout_math.py (10pt/8pt Floor + Bottom Margin Guard)"]
        FW["exporters/format_writers.py (DOCX/XLSX/HTML/TXT/MD)"]
        EP3["exporters/epub3_exporter.py (IDPF EPUB 3)"]
        OV["services/output_viewer.py"]
    end

    subgraph AIAndEditorial["4. DigitalOcean AI, Editorial Studio & Benchmarks"]
        RTS["services/runtime_secrets.py"]
        AV["services/admin_vault.py (AES-256-GCM Zero-SSH Vault)"]
        AUL["services/ai_usage_ledger.py (RBAC Budgets + Reservations)"]
        LAF["services/local_ai_formatter.py"]
        ESU["services/editorial_studio_ui.py"]
        BQB["services/book_quality_benchmark.py (qwen3.8-max Critic Default)"]
    end

    subgraph Modules["5. Governance & Admin-Toggleable Modules"]
        MR["services/module_registry.py"]
        ADB["services/auth_db.py (Users, Sessions, RBAC, Module Flags)"]
        SH["services/self_healer.py + runtime_incident_store.py"]
        NF["nyayaflow/* (30 modules — Legal Practice Suite)"]
        IF["invoiceflow/* (7 modules — VIM & ERP Adapters)"]
    end

    UI --> Fleet
    UI --> Pipeline
    UI --> ExportViewer
    UI --> AIAndEditorial
    UI --> Modules
    GJ --> PGE --> PG
    DJS --> PGE
    RTS --> AV
    RTS --> AUL
    MR --> NF
    MR --> IF
    UI --> NFC
```

---

## 3. SQLite Databases & Persistent Storage Map

| Database / Store | Location | Purpose & Key Tables |
|---|---|---|
| **Auth & Governance DB** | `storage/localai_app.db` | `users`, `sessions` (SHA-256 token digests), `system_settings` (singleton `id = 1`), `system_module_config` (`nyayaflow_ai`, `invoiceflow_ai`, `ai_correction_studio`), `audit_log`. |
| **Admin Credential Vault** | `storage/admin_vault.db` + `~/.localai_secrets/vault.master.key` (`0600`) | **AES-256-GCM** encrypted credentials (`do_personal_access_token`, `do_model_access_key`, `do_polish_model`, `do_legal_model`, `do_spaces_*`, `ollama_host_url`, `huggingface_token`). Lost-key guard enabled. |
| **AI Usage & RBAC Budgets** | `storage/ai_usage_ledger.db` | `ai_usage_log`, `user_ai_budgets`, budget reservations, and `global_ai_budget_policy`. |
| **Durable Background Jobs** | `storage/durable_jobs.db` | Session-independent `background_jobs` + `job_events`, atomic page checkpoints, and WP2 `publish_gate_verdict` export blocking. |
| **GPU Fleet Run Ledger** | `storage/gpu_fleet_runs.db` | Shared ephemeral H100 run lifecycle & orphan watchdog tracking. |
| **NyayaFlow Fleet State** | `storage/nyayaflow_fleet_state.db` | Node 3 droplet state, power status, release SHA parity, and VPC info. |
| **Book Lineage & Deduplication** | Per-tenant `book_lineage.db` | `source_books` (SHA-256) ↔ `translated_books` lineage and dedup. |
| **Offline Book RAG & Glossary** | Per-tenant `rag/knowledge_index.db` | SQLite WAL + FTS5 indexed chunks + `rag_glossary`. |
| **Editorial Refresh-Safe Draft** | Per-tenant `editorial_drafts/latest_editorial_draft.json` | Atomic JSON snapshot preserving Editorial Studio state across F5 refreshes. |

---

## 4. Publishing Quality & Security Gates

1. **WP1 Stage 8 Floors & Margin Guard:** `10 pt` body / `8 pt` minimum floors, `insert_htmlbox` failure checks, continuation-page overflow routing, header-rule stripping, trailing-space text layer, and `_lowest_text_y` bottom-margin protection (`0.08` fraction unless source prints a lower footnote).
2. **WP2 Reader-Level Publish Gates (`G1–G10`):** Async subprocess evaluation (`services/gate_jobs.py` → `services/publish_gate_enforcer.py` → `tools/publish_gate/gates.py`) directly on the rendered PDF. Failing or pending gates block `OUTCOME_READY`/`CLOSED` transitions.
3. **WP3 Entry Chunker & Book Bible Engine:** `services/book_bible_engine.py` + `bible/*.json` (`provisional` until human editor locks it; WP3 Human Gate UI still pending).
4. **AI Critic Default:** `services/book_quality_benchmark.py` defaults to `qwen3.8-max` (retired `llama3.3-70b-instruct` fallback).
5. **Pre-Release Book Check:** `tools/release_book_check.py` compares saved book pages between live and candidate releases before symlink swap.
6. **Optional Modules (`services/module_registry.py`):** Both **NyayaFlow AI** (`nyayaflow/*`) and **InvoiceFlow AI** (`invoiceflow/*`) are admin-toggleable behind cached feature flags.

---

## 5. Offline Verification Suite

```powershell
# Windows local dev (.venv)
.\.venv\Scripts\python.exe -m pytest -q tests/test_no_undefined_names_ast.py tests/test_code_self_audit.py tests/test_single_final_pdf_rebuild_door.py tests/test_gpu_setup_precheck.py tests/test_bottom_margin.py tests/test_book_quality_benchmark.py
.\.venv\Scripts\python.exe scripts/run_remaining_tests.py
```

For Linux CI/CD, see `.github/workflows/ci.yml` and `.github/workflows/cd.yml` (offline desktop-default suite + `scripts/run_remaining_tests.py` + `APP_EXECUTION_MODE=server` tenant/security subset).
