# Publish gate scorecard

- source: `samples/golden/source_EN_p1-20.pdf`
- output: `samples/golden/baseline_HI_p1-20.pdf`

| Gate | Name | Status | Value | Threshold |
|---|---|---|---|---|
| G1 | Script purity | FAIL | 9 | 0 |
| G2 | Completeness | FAIL | 52 | 0 |
| G3 | Fragments | FAIL | 10 | 0 |
| G4 | Type size | FAIL | 21114 | 0 |
| G5 | Collisions | FAIL | 25 | 0 |
| G6 | Text layer | FAIL | 381 | 0 |
| G7 | Consistency | FAIL | 0.3333 | 1.0 |
| G8 | Numbers/dates | FAIL | 0.8163 | 1.0 |
| G9 | TOC | FAIL | 0.32 | 1.0 |
| G10 | Leftover Latin | FAIL | 3 | 0 |
| G11 | Engineering | PASS | True | True |
| A1 | Advisory QE ranking (never a gate) | ADVISORY | 0.8546 | report only |

pass=1 fail=10 pending=0
ALL GATES PASSED: NO
