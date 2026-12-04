# Phase 19 Layout Engine Architecture Decision Record

## Context
Our deployed production stack runs on **Python 3.14.8**, **Streamlit 1.67**, **PyMuPDF**, and local **IndicTrans2** (`translation/indictrans2_translator.py`) on a memory-constrained VPS (no GPU, `OMP_NUM_THREADS=1`). Multi-page books and technical PDFs require:
1. Exact page count preservation (`output_pages == input_pages`).
2. Multi-column reading order without scrambling.
3. Zero text-over-image and zero text-over-formula collisions.
4. Zero wheel/ABI breakage in the main Python 3.14 virtual environment.

## Decision: 3-Tier Pluggable Layout Architecture

| Tier | Engine | When Used | RAM Impact | Strengths |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 1 (Default)** | `native_formula_math` (`ocr/hybrid_page_router.py` + `exporters/layout_math.py`) | Default on low-RAM VPS and whenever Tier 2 is absent | **0 extra RAM** | Native math/formula detection (`CMMI`/`CMSY`/Unicode math/equations) routes formulas into protected non-redacted obstacles; Recursive XY-Cut columns; 1D interval subtraction (`0` collisions); 2px background match. |
| **Tier 2 (Preferred Optional)** | **DocTranslater** (isolated venv or Docker) via `127.0.0.1:8099/v1` | Complex academic/STEM PDFs when `doctranslater` CLI + loopback bridge are active | Isolated container/process | Preserves exact PDF coordinate IR, YOLO figure/formula segmentation, and calls our local IndicTrans2 OpenAI bridge with LaTeX masking. |
| **Tier 2 (Secondary Optional)** | **Yanfu** (`marker-pdf`, isolated venv or Docker) via `127.0.0.1:8099/v1` | Scanned/hybrid academic PDFs when `yanfu` CLI + loopback bridge are active | Isolated container/process | Strong Markdown/LaTeX reconstruction for scanned academic papers; avoided in main venv due to heavy `torchvision`/PDF dependencies. |

## Why DocTranslater Is Preferred Over Yanfu for Tier 2
1. **Exact PDF Coordinate Fidelity:** DocTranslater operates on a geometric PDF intermediate representation (preserving exact page dimensions, embedded image coordinates, and bounding boxes), whereas Yanfu's `marker-pdf` pipeline converts through Markdown first, which can alter page counts and exact column geometry.
2. **Zero Main-Venv Risk:** Neither DocTranslater nor Yanfu is installed into `./venv` (Python 3.14.8). Both run optionally in isolated containers (`docker-compose.yml`) or separate virtual environments communicating strictly over the loopback-only stdlib bridge (`services/indictrans_openai_bridge.py` on `127.0.0.1:8099`).
3. **Zero External LLM Dependency:** All tiers translate exclusively through local `IndicTrans2Translator.translate_batch(...)`, serialized via `indictrans2_inference_slot` and verified by `translation/script_guard.py`.
