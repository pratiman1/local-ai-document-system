# PROGRESS

Branch `feat/publishing-grade`. Gate values are fixed in `tools/publish_gate/config.py`; nothing has been relaxed.

## Iteration log

| Iter | Target | Before → After (all gates) | Commit | Notes |
|---|---|---|---|---|
| 0 | Harness scaffold + first measurement on golden raw export | G1 9 FAIL · G4 21,114 chars below floor (92.4%) FAIL · G5 957 FAIL · G8 82.6% FAIL · G10 5 FAIL · G2,G3,G6,G7,G9,G11 PENDING | (this commit) | Baseline measurement, no fix yet |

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

## Open questions for the owner (no change made until answered)

1. **G4 body floor 10 pt:** 92.4% of chars in the raw export are below 10 pt. In the exact-copy path Hindi is squeezed into English bboxes, so a 10 pt floor will force overflow routing (continuation pages) for almost every page. This is expected, not a harness bug, but confirm the 10 pt default is intended for Hindi.
2. **G10 and Roman numerals:** page folios such as `xi`, `ii`, `viii` are flagged as leftover Latin. The allow-list in the brief names acronyms/ISBN/URLs/emails only. Allow Roman-numeral folios? (I will not add them without your answer.)
3. **G8 and folios:** printed page numbers (11, 12, 13 …) and TOC page references (455, 499 …) are counted as "missing numbers". Several are real TOC losses (G9). Confirm whether running folios should be excluded from G8.
4. **G5 text-overlap = 949** looks inflated by tight Hindi leading (adjacent lines overlapping bboxes). Rule strike-through (4) and header-zone intrusions (4) are credible. I will refine the overlap rule (glyph-level instead of line bbox) as the first harness fix and log it; the 0 threshold stays.

## Blockers

- G2 needs LaBSE (not installed); G6 needs poppler `pdftotext` (not installed). Waiting for install approval.
