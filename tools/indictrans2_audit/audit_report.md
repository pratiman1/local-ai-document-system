# Offline IndicTrans2 (EN → HI) Pipeline vs. Model Fault-Isolation Audit Report

- **Active Engine:** `IndicTrans2 (AI4Bharat Offline Engine)` (`device=cpu`, `ct2=False`)
- **Functional Cases (`test_dataset.json`):** `10`
- **Length Ladder Cases (`length_ladder.json`):** `8`

## 1. Functional Test Cases (`TC01` – `TC10`): Pipeline vs. Direct Model Bypass

| Case | Words | In Sents | Out Sents | Truncated | Missing Names | Invented | Ratio | Result | Fault Owner |
|---|---:|---:|---:|---|---|---|---:|---|---|
| `TC01` | 13 | 1 | 1 | no | none | none | 1.23 | **PASS** | `none` |
| `TC02` | 167 | 10 | 10 | no | none | none | 1.09 | **PASS** | `none` |
| `TC03` | 420 | 21 | 22 | no | none | none | 1.25 | **FAIL** | `model` |
| `TC04` | 119 | 1 | 8 | no | Bruno Latour; Claus Offe; Wyndham Deedes; Viqar un Nisa Noon | none | 0.62 | **FAIL** | `both` |
| `TC05` | 59 | 3 | 3 | no | none | none | 1.44 | **PASS** | `none` |
| `TC06` | 49 | 4 | 6 | no | Ph.M. | none | 1.12 | **FAIL** | `both` |
| `TC07` | 0 | 0 | 0 | no | none | none | 1.00 | **PASS** | `none` |
| `TC08` | 25 | 4 | 2 | no | KEYA INTERNATIONAL PRESS LLP | none | 1.08 | **FAIL** | `both` |
| `TC09` | 93 | 3 | 4 | no | none | none | 1.03 | **FAIL** | `both` |
| `TC10` | 39 | 2 | 3 | no | Franklin D. Roosevelt | none | 1.13 | **FAIL** | `pipeline` |
| `LL01` | 28 | 3 | 3 | no | none | none | 1.18 | **PASS** | `none` |
| `LL02` | 50 | 5 | 5 | no | none | none | 1.22 | **PASS** | `none` |
| `LL03` | 128 | 8 | 8 | no | none | none | 1.08 | **PASS** | `none` |
| `LL04` | 160 | 10 | 10 | no | none | none | 1.06 | **PASS** | `none` |
| `LL05` | 206 | 14 | 15 | no | none | none | 1.07 | **FAIL** | `pipeline` |
| `LL06` | 309 | 22 | 23 | no | none | none | 1.05 | **FAIL** | `pipeline` |
| `LL07` | 400 | 27 | 29 | no | none | none | 1.04 | **FAIL** | `pipeline` |
| `LL08` | 613 | 41 | 44 | no | none | none | 1.04 | **FAIL** | `pipeline` |

## 2. Length Ladder (`LL01` – `LL08`): Pipeline vs. Unchunked Raw Model

| Rung | Words | Subword Tokens | Expected Sents | Pipeline Out Sents | Raw 1-Call Out Sents | Raw Sent-by-Sent |
|---|---:|---:|---:|---:|---:|---:|
| `LL01` | 28 | 36 | 3 | 3 (OK) | 3 (OK) | 3 |
| `LL02` | 50 | 62 | 5 | 5 (OK) | 5 (OK) | 5 |
| `LL03` | 128 | 169 | 8 | 8 (OK) | 7 (DROP) | 8 |
| `LL04` | 160 | 204 | 10 | 10 (OK) | 9 (DROP) | 10 |
| `LL05` | 206 | 265 | 14 | 15 (SPLIT (+1 danda)) | 10 (DROP) | 14 |
| `LL06` | 309 | 392 | 22 | 23 (SPLIT (+1 danda)) | 10 (DROP) | 22 |
| `LL07` | 400 | 510 | 27 | 29 (SPLIT (+2 danda)) | 10 (DROP) | 27 |
| `LL08` | 613 | 779 | 41 | 44 (SPLIT (+3 danda)) | 10 (DROP) | 41 |

## 3. Final Verdict & Recommendations

- **Overall Pass Rate:** **8 / 18 (`44.4%`)**
- **Raw Model Input Limit & Safe Chunk Size:** Raw single-call IndicTrans2 first dropped sentences at **LL03** (`128` words / `169` tokens -> `7/8` sentences). Last 100% complete single-call rung: **LL02** (`50` words / `62` tokens). **Safe Raw Model Chunk Size (with 20% safety margin): `40` words / `49` tokens.**
- **Pipeline Chunking Status:** Chunked Pipeline lost **0 sentences** across all **8/8** length-ladder rungs up to `613` words / `779` tokens (note: starting at **LL05** `206` words, middle-initial period-to-danda `ए.` -> `ए।` adds `+1` extra danda split without dropping content).

### Top 5 Most Serious Failures
1. **`TC08` (Publisher details and year (no invention check))** — Owner: `both` · Issues: `sentence_mismatch(2!=4); missing_names(KEYA INTERNATIONAL PRESS LLP)`
2. **`TC04` (Long list of names only (contents page style))** — Owner: `both` · Issues: `sentence_mismatch(8!=1); missing_names(Bruno Latour,Claus Offe,Wyndham Deedes,Viqar un Nisa Noon); ratio_out_of_range(0.62); bullet_separator_mismatch(0!=33)`
3. **`TC06` (Known bad translations from the earlier audit)** — Owner: `both` · Issues: `sentence_mismatch(6!=4); missing_names(Ph.M.); missing_must_translate(मनुष्य के कर्तव्य,मास्टर,उत्साही सांख्यिकीविद्)`
4. **`TC10` (Page boundary: sentence broken across two pages)** — Owner: `pipeline` · Issues: `sentence_mismatch(3!=2); missing_names(Franklin D. Roosevelt)`
5. **`TC09` (Sentence with a long tail (cut-off trap))** — Owner: `both` · Issues: `sentence_mismatch(4!=3); missing_must_translate(केस मैनेजमेंट,पैरवी)`

### Recommended Architectural Fix
1. **Enforce Sentence-Boundary Chunking Below Safe Token Limit:** Never feed paragraphs exceeding the safe subword token budget in a single unchunked IndicTrans2 call; split strictly on abbreviation-safe sentence boundaries (`max_chars <= 350` / `<= safe_tokens`) before `IndicProcessor.preprocess_batch()`.
2. **Protect Bullet-Separated Name Lists Before Inference:** Split bullet-separated sequences (`A • B • C`) on the bullet glyph, translate/transliterate each item independently, and rejoin with ` • ` so neural attention cannot collapse or merge adjacent names.
3. **Hard Post-Chunk Completeness Assertion:** Compare output sentence count and word ratio (`>= 0.65`) per chunk immediately after decoding; if truncated or ending in an unprompted ellipsis, automatically re-decode sentence-by-sentence.
