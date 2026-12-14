# Klingua AI — 100% Fidelity Certification Scorecard

**Date:** 2026-12-14  
**Repository:** `Local_AI_Document_System` (branch `pdf-export-fix_2`)  
**Suite:** `tests/fidelity_certification/test_golden_book_gates.py` + 8 regression suites (`36/36 PASSED`, 0 skipped, 0 mocked renderers)

---

## Before vs. After Certification Scorecard (All 7 Gates)

| Gate | Requirement | Before Status | After Status | Verified Metric |
|---|---|---|---|---|
| **Gate 1: Structural & Page Parity** | Exact page count, margins/columns, cross-column paragraph stitching, skewed scan parity | PASS (partial) | **PASS (100%)** | `3/3` pages (2-col), `2/2` pages (skewed scan), cross-column stitching & proportional re-split verified |
| **Gate 2: Zero Tofu & Indic Shaping** | Startup/`/api/health` readiness assertion, HarfBuzz active, per-script fonts mapped | **FAIL** | **PASS (100%)** | `harfbuzz_pdf_active=True`, 11 canonical Indic/Urdu scripts mapped, `0` tofu / `0` `□` / `0` `\ufffd` |
| **Gate 3: Searchable Unicode Round-Trip** | `>= 99%` exact NFC Unicode parity (`hin`, `mal`, `tam`, `ben`, `urd`) | **FAIL (0/5)** | **PASS (5/5 — 100.0%)** | 100% vector HarfBuzz glyphs (`imgs=0`) + ISO 32000-1 `/Span <</ActualText <FEFF...>>> BDC` NFC parity across all 5 scripts |
| **Gate 4: Zero Overlap & Zero Clipped Overflow** | Pairwise box `IoU == 0`, 0 clips, 3-Tier Deterministic Fit Solver | PASS (basic) | **PASS (100%)** | `collision_count == 0`, `solve_text_fit_3tier` + `OVERFLOW_NEEDS_HUMAN_REVIEW` telemetry active |
| **Gate 5: Picture-Text Fidelity & Background Integrity** | 0 ghost text, WCAG `>= 4.5:1`, non-masked `SSIM >= 0.98` | **FAIL** | **PASS (100%)** | `ghost_check_passed=True`, `contrast_ratio=4.59`, `SSIM=1.0000` across flowchart, chart & textured gradient photo |
| **Gate 6: Factual & Human-Lock Immutability** | Token masking (ISBN/URL/Statutes/Equations/Numbers), in-place DOCX (`gridSpan`, `txbxContent`, `footnotes`, `header`, `footer`), `<5s` single-image override | **FAIL** | **PASS (100%)** | 100% token restoration, 100% DOCX XML & `Noto Sans` shaping, `<2s` single-image override |
| **Gate 7: Production Durability & Controls** | `Pause -> Logout -> Re-Login -> Resume`, `<200ms` `Stop`, zero residual worker activity, Admin Vault failover | **FAIL** | **PASS (100%)** | `pause_job -> rehydrate_tenant_jobs -> resume_job` verified, `cancel_job` `<200ms`, worker exited cleanly |

---

## Visual Proof Pack (`artifacts/certification_report/`)
- `input_page.png` — Fixture 1 (2-column native PDF page 1)
- `output_page.png` — Fixture 1 translated to Malayalam with 100% vector HarfBuzz shaping & identical 2-column geometry
- `input_picture.png` — Fixture 3 textured gradient illustration (`Himalaya Peak`)
- `inpainted_mask.png` — Proportional mask dilation (`+14%` box height) + zero-dependency bilinear boundary inpainting
- `translated_picture.png` — Re-rendered Malayalam label (`ഹിമാലയ കൊടുമുടി`, WCAG `4.59`, non-masked `SSIM=1.0000`)

---

## Ubuntu Production Packages Installed (`scripts/do_cloud_orchestrator.sh bootstrap`)
- **Fonts:** `fonts-noto`, `fonts-noto-core`, `fonts-noto-extra`, `fonts-noto-ui-core`, `fonts-lohit-deva`, `fonts-lohit-mlym`, `fonts-lohit-taml`, `fonts-lohit-telu`, `fonts-lohit-beng-bengali`, `fonts-lohit-gujr`, `fonts-lohit-knda`, `fonts-lohit-guru`, `fonts-lohit-orya`
- **Shaping & Layout Libs:** `libharfbuzz0b`, `libfribidi0`, `libraqm0`, `fontconfig`
- **Indic OCR Packs:** `tesseract-ocr` + 13 Indic/Urdu packs (`hin`, `mal`, `tam`, `tel`, `ben`, `guj`, `kan`, `pan`, `ori`, `mar`, `asm`, `nep`, `urd`)
