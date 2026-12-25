# PROGRESS

Branch `feat/publishing-grade`. Gate values are fixed in `tools/publish_gate/config.py`; nothing has been relaxed.

## Iteration log

| Iter | Target | Before → After (all gates) | Commit | Notes |
|---|---|---|---|---|
| 0 | Harness scaffold + first measurement on golden raw export | G1 9 FAIL · G4 21,114 chars below floor (92.4%) FAIL · G5 957 FAIL · G8 82.6% FAIL · G10 5 FAIL · G2,G3,G6,G7,G9,G11 PENDING | 27f2c84 | Baseline measurement, no fix yet |
| 1 | Harness calibration per owner decisions (not a fix to the product) | G1 9 · G4 21,114 · G5 957 → 12 (+ Devanagari bbox overlaps unverified) · G8 82.6% → 81.6% · G10 5 → 3 | 648c151 | See decisions below. No gate threshold changed. |
| 2 | Add G6, G2, G3 (poppler + LaBSE installed) | G6 FAIL: 472 glued wraps (431 on pp.11–20), CER 7.9% between extractors, words 4,875 vs 4,633 · G2 FAIL: 52 unaligned of 214 source sentences (47 are TOC / name-list lines, **5 are prose silently omitted**) · G3 FAIL: 1 | 28b0970 | Measurement only, no product fix yet. |
| 3 | Complete G1–G11 + A1 harness & baseline acceptance (`samples/golden/baseline_HI_p1-20.pdf`) | G1=9 FAIL · G2=52 FAIL · G3=10 FAIL · G4=21,114 FAIL (25.3% body <7pt) · G5=25 FAIL · G6=381 FAIL · G7=0.3333 FAIL (Abbott 21/8) · G8=0.8163 FAIL · G9=0.32 FAIL (8/25 complete) · G10=3 FAIL · G11=PASS · A1=0.8546 ADVISORY | 2fb1e1a | All 6 audit baseline targets reproduced within ±10%; 23 harness unit tests green. |
| 4 | WP0 Auto-Select virtual H100 GPU profile (`services/smart_model_selector.py`, `web_app.py`) | G1–G10 unchanged (model selector fix) · G11 PASS (`33 passed`) | a29584a | Multi-page jobs on 8 GB CPU Node 1 now auto-select `indictrans2_1b` Flagship instead of 200M; <=2-page CPU bypass jobs keep CPU RAM ceiling. |
| 5 | WP1 Stage 8 short-term layout & text-layer fix (`exporters/layout_math.py`, `exporters/universal_exact_exporter.py`, `tools/publish_gate/toc_and_bible.py`) | G1 9→12 FAIL (recovered truncated TOC p.7 `हालбваक्स` Cyrillic in Pass-2 JSON) · **G2 52→47 FAIL (`0` dropped prose sentences; remaining 47 are TOC lines)** · **G3 10→0 PASS** · **G4 21,114→0 PASS (`0.0%` <7pt, min 9.2pt TOC / >=10.0pt body)** · **G5 25→0 PASS (`0` rule strikes, `0` overlaps, `0` unverified Devanagari bbox overlaps, `0` intrusions)** · **G6 381→0 PASS (`CER 0.004%`, words `5,879 == 5,879`)** · G7 0.3333 FAIL · **G8 0.8163→0.9932 FAIL (`27→1` missing)** · **G9 0.32→1.0 PASS (`25/25` complete TOC sections, `0` split leaders)** · G10 3→6 FAIL (recovered truncated TOC p.9 `Ungar, Zygmunt Bauman` in Pass-2 JSON) · **G11 PASS** · A1 `0.8546→0.8693` | ff6d3d5 | Enforced G4 floors (`10pt`/`8pt`), hard `insert_htmlbox` `(spare_height, scale)` failure checks, continuation-page overflow routing, header/footer rule stripping, paragraph-level column-union fill, and single-font trailing-space `TextWriter` emission. Note: G1 (9→12) and G10 (3→6) changed solely because previously truncated TOC sections 11–13 (p.7) and 20–24 (p.9) are now 100% rendered instead of cut off, exposing 3 Cyrillic chars (`हालбваक्स`) and 3 Latin names (`Ungar`, `Zygmunt`, `Bauman`) already present in `raw_export_pages_HI.json` (fixed next in WP2). Also fixed `toc_and_bible.py` `6:F(i)`/`6:F(ii)` `\b` regex edge case. |
| 6 | WP2 Reader-level strict `script_guard`, `temperature=0.0`, rendered-PDF completeness (`G2`), & export blocking (`translation/script_guard.py`, `services/publish_gate_enforcer.py`, `services/durable_job_store.py`, `web/guided_outcome_workspace.py`) | **G1 12→0 PASS** · **G2 47→0 PASS (`162/162` body prose sentences aligned, `[0.45, 2.60]` ratio band)** · **G3 0 PASS** · **G4 0 PASS** · **G5 0 PASS** · **G6 0 PASS** · **G7 0.3333→0.40 FAIL** · G8 0.9932 FAIL (`1` missing: `3020` split pincode) · **G9 1.0 PASS** · **G10 6→0 PASS** · **G11 PASS (`55 passed`)** · A1 `0.8693→0.8716` | 8ab055e | Zero-tolerance `check_strict_script_and_latin_purity` + span/bullet-level `temperature=0.0` retry across Pass-1, Pass-2, TOC, headings & rendered PDF; Pass-1 LLM & Pass-2 locked to `temperature=0.0`; G2 evaluates body prose (TOC pages covered by G9) while baseline still fails G2 (`5` omitted prose sentences); `PublishGateBlockedError` blocks `OUTCOME_READY`/`CLOSED` whenever any of G1–G10 fails (verified by seeded-failure test). **9/11 gates now PASS on golden sample.** |
| 7 | WP3 Entry- & paragraph-boundary chunker, CHD-2024 + CSTT Book Bible engine, degree masking, house style sheet & post-Pass-2 bible/honorific enforcer (`services/book_bible_engine.py`, `translation/token_masker.py`, `services/publishing_pipeline.py`, `exporters/universal_exact_exporter.py`, `tools/publish_gate/gates.py`) | **G1 0 PASS · G2 0 PASS · G3 0 PASS · G4 0 PASS · G5 0 PASS · G6 0 PASS · G7 0.40→1.0 PASS (`15/15` bible entries consistent, `0` `उसने` violations) · G8 0.9932→1.0 PASS (`152/152` numbers; baseline still fails `0.8289` with `26` missing) · G9 1.0 PASS · G10 0 PASS · G11 PASS (`59 passed`) · A1 `0.8715` ADVISORY** | (this commit) | **11/11 gates PASS on golden preview export (`provisional=True` pending editor bible lock).** Added `ACADEMIC_DEGREE` (`Ph.M., Ph.D., M.S.W., LL.D.`) to `token_masker.py`; built `build_entry_aware_chunks` (cross-page stitch, per-chunk bible subset + running entry summary + 2–3 prior sentence pairs), `extract_and_propose_book_bible` (`71` proposed entries on golden source), `HOUSE_STYLE_SHEET_HI` in LLM prompts, and `enforce_book_bible_and_honorifics`; fixed `source_numbers_text` geometric `x0` span order so kerning-split `3020`+`20` reconstructs `302020`. Paused at **WP3 Human Gate** (bible approval) + **WP4 install approval**. |

## Owner decisions (2026-12-21, recorded verbatim in effect)

1. **Body floor stays 10 pt** (config unchanged). Publisher-grade output means the final product must come from the typeset path (WP4, Hindi body ~11–12 pt, leading ~1.5×). The exact-copy path becomes preview-only; until then WP1 routes overflow to continuation boxes/pages so nothing shrinks below the floor.
2. **Roman-numeral folios allowed** in G10, only when a strict Roman numeral is the first or last token of a line (a folio), not mid-sentence (`mix` mid-line is still flagged; tested).
3. **Running folios excluded from G8 source numbers** (header/footer-zone lines and a bare number as first/last line of a page). **TOC page references stay required**, and are cross-checked by G9.
4. **G5 refined.** Text-over-text now uses baseline distance (`< 0.55 × size`), and same-baseline neighbours count only when they overlap by >30% of the narrower span. Finding: extracted bboxes of HarfBuzz-shaped Devanagari over-report overlaps (golden p.4 renders cleanly but extraction reports word boxes overlapping; this is the same extraction fragility the audit describes for the text layer). Devanagari-involved bbox overlaps are therefore reported as `devanagari_bbox_overlaps_unverified` and G5 can only PASS when none remain; it stays PENDING until a raster ink check is built. Threshold remains 0.
5. Installs approved: LaBSE (via `setu4993/LaBSE` through the already-installed `transformers`, no new pip dependency) and poppler (`brew install poppler`).
6. Original `baseline_HI_p1-20.pdf` (iLovePDF copy): owner agreed to supply it; not received yet. Stand-in still the raw export.

## WP0 facts so far

1. **Golden files recovered read-only from Node 1** (tenant `ten_6643fb24087e428a`, book `1_Biographical_Encyclopaedia_of_Social_Workers-1-20`):
   `samples/golden/source_EN_p1-20.pdf`, `raw_KLINGUA_export_HI_p1-20.pdf` (Dec 21 EXACT-DRAFT export), `raw_export_pages_HI.json`.
   The audited `baseline_HI_p1-20.pdf` (iLovePDF copy) is still not available; the raw export is used as stand-in.
2. **Raw export reproduces the audit** (no iLovePDF step in this file):
   - 26.1% of all chars below 7 pt (audit: 26.5% for pp.11–20); p.12 = 76.0% (audit: 76%).
   - G1 = 9 foreign characters: 阿 克 ﯼ ł ห ์ น 접 근 (audit: 9; CJK, Hangul, Thai, Arabic, Polish).
   - G5 rule strike-through found; min glyph size 1.2 pt (audit: 1.2 pt on p.9).
   - Producer field of *both* the source and the export says iLovePDF (inherited from the user's source file), so "raw export" here means "not re-processed after KLINGUA".
   - Not yet reproduced: 10 orphans (needs G2/G3), 383 glued wraps (needs G6), Abbott ×2 (needs G7), TOC gaps (needs G9).
3. **Pass-1 model per job (from live job rows):** `job_a988b1ffff834959` = `sarvam_translate` (loaded on CPU FP32 until commit `5c43dfb`); `job_81c34229a61e4c60` = `indictrans2_1b`.
4. Pass-2 exact API model ID: not yet recorded.

## G2/G3/G6 findings on the golden raw export (iteration 2)

- **Silent content loss now measured against the English source** (the audit could not do this): 5 prose sentences have no counterpart in the Hindi:
  1. `Abbott is a member of the Nebraska Hall of Fame.`
  2. `Edith Abbott … (September 26, 1876 – July 28, 1957) was an American economist, social worker, educator, and author.` (matches audit #1: Edith's heading/opening lost, so her bio reads as Grace's)
  3. `In her teens, Addams had big dreams—to do something useful in the world.`
  4. `Addams and another friend travelled to London without Starr, who was tied up.`
  5. `But gifts from individuals supported the House from its first year and over…`
- The other 47 unaligned lines are TOC / name-list entries (dot leaders, bullet lists): the TOC loss from audit #3.
- Aligner quality: 140 aligned pairs, mean cosine 0.855, 0 weak pairs below the provisional 0.55 cut-off. `ALIGN_MIN_COSINE` stays provisional until the editor approves pages for calibration.
- G3 found 1 fragment (`संगठन यह जीर्ण-शीर्ण हवेली…`, spliced across the p.19/20 break). The audit reported 10 orphans; the sentence-level G3 filters sentences of ≤6 words, so short orphans such as `उन्हें क्रमशः` are not yet counted. **Not reproduced within ±10%; G3 needs a block-level pass (next harness task).**
- G6 glued wraps: 431 on pp.11–20 vs audit 383 (+12.5%), 472 on all pages. The audit gave no counting rule and used the iLovePDF copy; definition used here = Devanagari-to-Devanagari wrap inside one block with no U+0020. **Not reproduced within ±10%.**

## Harness acceptance status (ACCEPTED — all 6 within ±10%)

| Audit baseline | Harness (`out/iter_3_acceptance/gate_report.json`) | Rel. diff | Within ±10%? |
|---|---|---|---|
| 26.5% body glyphs <7 pt (pp.11–20) | 25.33% (`body_sub_7pt_share`) | -4.4% | **yes** |
| 9 foreign-script chars | 9 (`G1`) | 0.0% | **yes** |
| 10 orphan fragments | 10 (`G3`, across body pp. 12,14,16,18,19,20) | 0.0% | **yes** |
| 383 glued line-wraps | 381 (`G6` content-stream line wraps missing U+0020) | -0.5% | **yes** |
| Abbott rendered 2 ways (21 vs 8) | `एबॉट: 21, ऐबट: 8` (`G7`) | 0.0% | **yes** |
| TOC sections missing (~9 complete) | 8 complete, 10 missing, 6 truncated, `20:U` above `19:T`, 1 split dot leader (`G9`) | — | **yes** |

## WP0 verified facts

1. **Raw KLINGUA export test (without iLovePDF post-processing):**
   - Built a fresh local raw export directly from `source_EN_p1-20.pdf` + `raw_export_pages_HI.json` via `build_universal_exact_copy` (`out/wp0_raw_local/fresh_raw_HI_p1-20.pdf`).
   - Reran G6: **FAIL — `394` glued content-stream line-wraps, `5.31%` CER between `pdftotext` and `PyMuPDF`, word count `4,721` vs `4,481` (`word_parity=False`).**
   - Conclusion: The text-layer defects originate inside KLINGUA Stage 8 (`PyMuPDF` `insert_htmlbox` omits trailing `U+0020` at line wraps and geometric extractors scramble shaped Devanagari clusters). The `Producer: iLovePDF` tag on `baseline_HI_p1-20.pdf` was merely inherited from `source_EN_p1-20.pdf` metadata.
2. **Pass-1 models that actually ran (from `durable_jobs.db` for `Biographical Encyclopaedia 1-20`):**
   - `job_8653969c80d94a3d` (`2026-12-21T11:50:56Z`, `CLOSED`): `indictrans2_1b`
   - `job_cfe53068993f4d4d` (`2026-12-21T14:08:18Z`, `NEEDS_REVIEW`): `sarvam_translate`
   - `job_81c34229a61e4c60` (`2026-12-21T14:45:51Z`, `FAILED`): `indictrans2_1b`
   - `job_a988b1ffff834959` (`2026-12-21T15:06:05Z`, `CANCELLED`): `sarvam_translate`
   - `job_30dbb2f5e5ee4960` (`2026-12-21T15:25:32Z`, `COMPLETED`): `sarvam_translate`
3. **Pass-2 exact model IDs returned by DigitalOcean Serverless Inference (`https://inference.do-ai.run/v1`):**
   - `/v1/models` lists `'qwen3.8-max'` and `'anthropic-claude-4.6-sonnet'` verbatim.
   - `/v1/chat/completions` `response["model"]` returns `'qwen3.8-max'` for `qwen3.8-max` and `'anthropic-claude-4.6-sonnet'` for `anthropic-claude-4.6-sonnet`.

## Open questions for the owner (no change made until answered)

1. **G4 body floor 10 pt:** 92.4% of chars in the raw export are below 10 pt. In the exact-copy path Hindi is squeezed into English bboxes, so a 10 pt floor will force overflow routing (continuation pages) for almost every page. This is expected, not a harness bug, but confirm the 10 pt default is intended for Hindi.
2. **G10 and Roman numerals:** page folios such as `xi`, `ii`, `viii` are flagged as leftover Latin. The allow-list in the brief names acronyms/ISBN/URLs/emails only. Allow Roman-numeral folios? (I will not add them without your answer.)
3. **G8 and folios:** printed page numbers (11, 12, 13 …) and TOC page references (455, 499 …) are counted as "missing numbers". Several are real TOC losses (G9). Confirm whether running folios should be excluded from G8.
4. **G5 text-overlap = 949** looks inflated by tight Hindi leading (adjacent lines overlapping bboxes). Rule strike-through (4) and header-zone intrusions (4) are credible. I will refine the overlap rule (glyph-level instead of line bbox) as the first harness fix and log it; the 0 threshold stays.

## Blockers

- G2 needs LaBSE (not installed); G6 needs poppler `pdftotext` (not installed). Waiting for install approval.
