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
| `TC04` | 119 | 1 | 1 | no | none | none | 1.00 | **PASS** | `none` |
| `TC05` | 59 | 3 | 3 | no | none | none | 1.44 | **PASS** | `none` |
| `TC06` | 49 | 4 | 4 | no | none | none | 1.10 | **FAIL** | `model` |
| `TC07` | 0 | 0 | 0 | no | none | none | 1.00 | **PASS** | `none` |
| `TC08` | 25 | 4 | 5 | no | none | none | 1.20 | **FAIL** | `both` |
| `TC09` | 93 | 3 | 4 | no | none | none | 1.03 | **FAIL** | `both` |
| `TC10` | 39 | 2 | 2 | no | none | none | 1.13 | **PASS** | `none` |
| `LL01` | 28 | 3 | 3 | no | none | none | 1.18 | **PASS** | `none` |
| `LL02` | 50 | 5 | 5 | no | none | none | 1.22 | **PASS** | `none` |
| `LL03` | 128 | 8 | 8 | no | none | none | 1.09 | **PASS** | `none` |
| `LL04` | 160 | 10 | 10 | no | none | none | 1.06 | **PASS** | `none` |
| `LL05` | 206 | 14 | 14 | no | none | none | 1.07 | **PASS** | `none` |
| `LL06` | 309 | 22 | 22 | no | none | none | 1.05 | **PASS** | `none` |
| `LL07` | 400 | 27 | 27 | no | none | none | 1.04 | **PASS** | `none` |
| `LL08` | 613 | 41 | 41 | no | none | none | 1.04 | **PASS** | `none` |

## 2. Length Ladder (`LL01` – `LL08`): Pipeline vs. Unchunked Raw Model

| Rung | Words | Subword Tokens | Expected Sents | Pipeline Out Sents | Raw 1-Call Out Sents | Raw Sent-by-Sent |
|---|---:|---:|---:|---:|---:|---:|
| `LL01` | 28 | 36 | 3 | 3 (OK) | 3 (OK) | 3 |
| `LL02` | 50 | 62 | 5 | 5 (OK) | 5 (OK) | 5 |
| `LL03` | 128 | 169 | 8 | 8 (OK) | 7 (DROP) | 8 |
| `LL04` | 160 | 204 | 10 | 10 (OK) | 9 (DROP) | 10 |
| `LL05` | 206 | 265 | 14 | 14 (OK) | 10 (DROP) | 14 |
| `LL06` | 309 | 392 | 22 | 22 (OK) | 10 (DROP) | 22 |
| `LL07` | 400 | 510 | 27 | 27 (OK) | 10 (DROP) | 27 |
| `LL08` | 613 | 779 | 41 | 41 (OK) | 10 (DROP) | 41 |

## 3. Final Verdict & Recommendations

- **Overall Pass Rate:** **14 / 18 (`77.8%`)**
- **Raw Model Input Limit & Safe Chunk Size:** Raw single-call IndicTrans2 first dropped sentences at **LL03** (`128` words / `169` tokens -> `7/8` sentences). Last 100% complete single-call rung: **LL02** (`50` words / `62` tokens). **Safe Raw Model Chunk Size (with 20% safety margin): `40` words / `49` tokens.**
- **Pipeline Chunking Status:** Chunked Pipeline lost **0 sentences** across all **8/8** length-ladder rungs up to `613` words / `779` tokens.

### Top 5 Most Serious Failures
1. **`TC09` (Sentence with a long tail (cut-off trap))** — Owner: `both` · Issues: `sentence_mismatch(4!=3); missing_must_translate(केस मैनेजमेंट,पैरवी)`
2. **`TC08` (Publisher details and year (no invention check))** — Owner: `both` · Issues: `sentence_mismatch(5!=4)`
3. **`TC06` (Known bad translations from the earlier audit)** — Owner: `model` · Issues: `missing_must_translate(मनुष्य के कर्तव्य,मास्टर,उत्साही सांख्यिकीविद्)`
4. **`TC03` (Full page, long text (Jane Addams, early life and education))** — Owner: `model` · Issues: `sentence_mismatch(22!=21)`

### Recommended Architectural Fix
1. **Enforce Sentence-Boundary Chunking Below Safe Token Limit:** Never feed paragraphs exceeding the safe subword token budget in a single unchunked IndicTrans2 call; split strictly on abbreviation-safe sentence boundaries (`max_chars <= 350` / `<= safe_tokens`) before `IndicProcessor.preprocess_batch()`.
2. **Protect Bullet-Separated Name Lists Before Inference:** Split bullet-separated sequences (`A • B • C`) on the bullet glyph, translate/transliterate each item independently, and rejoin with ` • ` so neural attention cannot collapse or merge adjacent names.
3. **Hard Post-Chunk Completeness Assertion:** Compare output sentence count and word ratio (`>= 0.65`) per chunk immediately after decoding; if truncated or ending in an unprompted ellipsis, automatically re-decode sentence-by-sentence.
