# KLINGUA AI — Application Architecture & Coding Principles
*Ingestion → Final Output · branch `pdf-export-fix_2` · live release `5c43dfb` · report only, nothing changed*

---

## 1. Fleet Topology (who runs what)

```mermaid
flowchart LR
  U["User Browser"] -->|"HTTP :80/:8501"| N1
  subgraph N1["Node 1 — Controller & Studio Hub (24/7, 4 vCPU CPU server)"]
    UI["Streamlit web_app.py"]
    JOBS["DurableJobStore (SQLite WAL)"]
    ORCH["gpu_ephemeral_orchestrator"]
    P2["Pass-2 Publisher Transcreation (DO Serverless LLM)"]
    LIB["Book Library / Studio / QA Dashboard"]
    WD["gpu-watchdog.timer (orphan sweeper)"]
  end
  N1 -->|"DO API: create from snapshot, SSH push code + job"| N2
  subgraph N2["Node 2 — Ephemeral H100 80GB (billed/hr, auto-destroyed)"]
    W["scripts/run_gpu_worker.py (headless)"]
    MT["Pass-1 MT: IndicTrans2 / Sarvam (CUDA)"]
  end
  N2 -->|"SCP handoff + sha256 manifest"| N1
  N1 -->|"DO Inference API"| LLM["qwen3.8-max / claude-4.6-sonnet"]
  N1 -.->|"separate server, on/off from Admin"| N3["Node 3 — NyayaFlow AI (legal)"]
```

| Node | Role | Lifecycle | Holds |
|---|---|---|---|
| Node 1 `<NODE1_PUBLIC_IP>` | UI, auth, job queue, library, Pass-2 LLM, final PDF rebuild | Always on | Source of truth: users, jobs, TM, books |
| Node 2 (H100) | Pass-1 translation only, headless | Created from golden snapshot per job → destroyed | Nothing permanent (scratch `/tmp/klingua_job_<id>`) |
| Node 3 | NyayaFlow legal module | Off until Admin toggles | Separate codebase (`nyayaflow/*`) |

**Release model:** versioned `releases/<sha>/` + atomic `current` symlink; `shared/` holds `storage`, `models`, `venv`. Deploy = tarball + SHA-256 verify + `os.replace` symlink swap + service restart (refuses if a GPU droplet or running job exists).

---

## 2. Pipeline: Book Ingestion → Final Output

```mermaid
flowchart TD
  A["1 Upload & Preflight"] --> B["2 Parse / OCR"]
  B --> C["3 Clean + Book Bible + Glossary lock"]
  C --> D["4 Pass-1 Machine Translation (H100)"]
  D --> E["5 Deterministic repair & guards"]
  E --> F["6 Pass-2 Publisher Transcreation (LLM)"]
  F --> G["7 QA, benchmark, human review"]
  G --> H["8 Layout rebuild & export"]
  H --> I["Library / Download / NyayaFlow"]
```

### Stage 1 — Upload & Preflight
- `services/upload_preflight.py`, `input_validator.py`, `book_metadata_scanner.py`: size/type policy (PDF, DOCX, PPTX, XLSX, HTML, EPUB, images), language auto-detect, page count, scanned ratio.
- `smart_model_selector.py` + `translation_models.py`: model readiness (disk), RAM-safe auto-selection or manual override.
- Job is persisted in `DurableJobStore` **before** any compute (client_request_id dedupes double-clicks → *one job, one card*).

### Stage 2 — Parse / OCR (`extractors/`, `ocr/`)
- Digital PDFs: PyMuPDF vector fast-path (lossless text + geometry).
- Scanned pages: `hybrid_page_router` → Tesseract (15 language packs) with adaptive retry (`<78` confidence → CLAHE/upscale/`--psm 6`), FFT deskew.
- Output: per-page units with bbox, reading order, block type (heading/paragraph/bullet/table/caption).

### Stage 3 — Clean, Book Bible, Glossary
- `publishing_pipeline.clean_ocr_and_deduplicate_pages`: strips running headers/footers, duplicate lines, OCR hyphenation.
- `extract_book_bible_entities`, `terminology_store` (SQLite), `consistency_memory`: recurring names/terms get **one** canonical target rendering for the whole book (glossary stored with the job so resume is identical).
- `token_masker`: literals (numbers, URLs, emails, ISBNs, acronyms, formulas) replaced with placeholders; restored + survival-verified after MT.
- `front_matter_guard.preclean_*`: drop-cap publisher names, split pincodes, spaced years.

### Stage 4 — Pass-1 Translation (Node 2 H100)
- `scripts/run_gpu_worker.py` (headless; no streamlit/PySide6/ui/web_app imports — enforced by `--self-check-imports`).
- Model chosen by `selected_model_id` → `_resolve_effective_worker_model_id` (IndicTrans2 1B auto-prefers CTranslate2 FP16 if weights present); Sarvam/Vāk run bf16 batched under `torch.inference_mode()`.
- Sentence/paragraph-level batching (never line-level), Translation Memory (`batch_optimizer.TranslationMemoryCache`, `is_human_locked` rows never overwritten), checkpoints every page, atomic `progress.json` heartbeat (+ live `nvidia-smi`).
- `gpu_stage_profiler` records per-stage seconds, GPU %, VRAM, CPU %.

### Stage 5 — Deterministic repair (no LLM)
`hindi_rules`, `script_guard` (target-script purity), `quality_checker.looks_truncated`, completeness gate (word-ratio, trailing ellipsis, empty), placeholder survival retry, glued-join/danda/acronym fixes, front-matter postclean. Failures → `needs_manual_review`, **never silently shipped**.

### Stage 6 — Pass-2 Publisher Transcreation (Node 1, H100 already destroyed → \$0 GPU)
- `publishing_pipeline.run_literary_copy_editor_pass(mode="publisher_transcreation")`: whole-page chunks (≤3800 chars) with `<source_text>` + `<draft_translation>` + previous-page tail as read-only context; temperature 0.2; formal-publisher prompt (Gate-0 validated).
- Safety: `EnhanceSafetyChecker` compares numbers/dates/URLs/emails against the **English source**; length-ratio [0.55–2.0]; transient API retry; fallback keeps Pass-1 text and flags the page.
- Frontier model selectable (`qwen3.8-max` default, `anthropic-claude-4.6-sonnet`, …) from DO Serverless Inference (Admin Vault key).

### Stage 7 — QA & Human Review
- `translation_qa_engine` (9 categories: mistranslation, missing, added, grammar, spelling, unnatural, terminology, transliteration, formatting) → paragraph-level EN|HI dashboard (`qa_review_ui`).
- `book_quality_benchmark` (completeness, numbers, readability, naturalness, layout parity) + optional AI critic; `human_authenticity_gate`/`originality_audit` for MT-calque detection (advisory, not authorship proof).
- Human edits set `is_human_locked` → no later stage may overwrite.

### Stage 8 — Layout rebuild & export
- **Single final-PDF rebuild door:** `build_universal_exact_copy` (exactly 2 call sites in `web_app.py`, test-enforced). Strips original text, re-flows translated text into original bboxes, HarfBuzz shaping (`indic_pdf_shaping`), embedded Devanagari/Indic fonts, min font-size shrink-then-flow (never clip), diagram OCR + label re-render (`image_text_translator`).
- Other formats via `exporters/format_writers` (DOCX, XLSX, HTML, EPUB3, TXT, MD).
- Outputs saved to the tenant Book Library with lineage (`book_lineage_store`) and an editable JSON sibling for fast Studio reopen.

---

## 3. Fleet Orchestration & Cost Control
1. Job enqueued on Node 1 → `gpu_ephemeral_orchestrator` creates H100 from **exact-name** golden snapshot (never fuzzy match), tag `klingua-ephemeral-gpu`.
2. Code pushed over SSH into `/opt/klingua-worker/releases/<sha>` (symlinked `shared/{models,venv}`); worker started with a job dir (spec, source, human-locked TM seed).
3. Heartbeat/stall monitor (no-progress timeout, hard wall-clock cap) → rescue checkpoint via SCP, then destroy.
4. Handoff: files + `handoff_manifest.json` (SHA-256), new TM pairs merged without overwriting human-locked rows.
5. `destroy_droplet_verified`: 4-check delete guard (tag present, ≠ Node 1 ID/IP, ≠ NyayaFlow ID/IP, name prefix) — fails closed.
6. Independent `localai-gpu-watchdog.timer` (systemd) sweeps orphans even if the web app is down.

---

## 4. Cross-Cutting Architecture

| Concern | Mechanism |
|---|---|
| Durability | `DurableJobStore` SQLite WAL, per-page checkpoints, resume with same glossary/model, atomic writes (`os.replace`) |
| Tenant isolation | `TenantJobContext` + `tenant_job_scope` (contextvar, verified-issuer minted); every storage path resolved through `resolve_within`; `contextvars.copy_context().run` when crossing threads |
| Secrets | `AdminCredentialVault` + `RuntimeSecretsService`; `scrub_cloud_secrets` masks `dop_v1_*`/`doo_v1_*`; never logged |
| Observability | `runtime_incident_store` (replaces silent `except: pass`), GPU stage profiler, health API `:8502/api/health` |
| Concurrency | single-flight locks/semaphores for heavy exports, non-blocking `start_or_poll_prepared_export`, bounded thread pools |
| Languages | `config/language_profiles.py` registry (13 languages): script, grammar checklist, glossary rules, RTL handling (Urdu untouched by Hindi rules) |

---

## 5. Coding Principles (enforced invariants)

1. **Headless server code is UI-free.** `services/`, `translation/`, `exporters/`, `extractors/`, `ocr/`, `scripts/` never import `streamlit`, `ui/*`, `main.py`, `nyayaflow/*`; `PySide6` only inside guarded `try/except ImportError` (skipped when `APP_EXECUTION_MODE=server` / `LOCALAI_NODE_ROLE=ephemeral_gpu_worker`).
2. **`main.py` and `ui/*` (desktop) are never touched** by server work.
3. **No silent failures.** No bare/`pass` excepts; failures go to `record_runtime_incident` and surface visibly (`test_code_self_audit.py` caps the debt and requires 0 violations).
4. **Never ship a silently short page.** Completeness gate → retry by sentence → flag `needs_manual_review`.
5. **Source of truth is the English text.** Safety checks (numbers, dates, URLs) compare against source, never against a broken draft.
6. **Protect before translate, verify after.** Mask → translate → restore → occurrence-count verify → retry/flag.
7. **One job, one card; single final-PDF rebuild door; durable jobs; tenant isolation** — all test-enforced (`test_single_final_pdf_rebuild_door.py`, `test_no_undefined_names_ast.py`).
8. **Human edits are sacred** (`is_human_locked`): machine upserts and later passes never overwrite.
9. **Target-script purity** with a protected-term allow-list (acronyms, gene names, brand names stay Latin; real untranslated sentences blocked).
10. **Fail closed on destructive/cost actions** (droplet delete guard, exact snapshot name resolution, deploy refuses when GPU/jobs active, no CPU fallback on a GPU worker).
11. **Small verified commits**, regression test per bug, gate = headless import check + targeted pytest suite + AST undefined-name audit before every deploy; deploy is atomic and reversible (symlink swap).
12. **Report only measured numbers** — telemetry/audit output, never estimates.

---

## 6. Known Gaps (from latest live evidence)
- `Auto-Select Model` probes Node 1 (CPU) not the H100 → picks 200M instead of IndicTrans2 1B; fix = virtual GPU profile when ephemeral-H100 mode is on.
- `indictrans2_1b_ct2` weights are not on Node 1 disk (only on snapshot, if converted).
- AI critic model (`llama3.3-70b`) gives unreliable Hindi orthography complaints → switch critic to `qwen3.8-max`/Claude.
- Rare script bleed in proper names from the LLM (e.g. Perso-Arabic letters in Hindi) → run `script_guard` on Pass-2 output.
