# Source/agent ablation

| Condition | Correct/N | Accuracy | # EvidenceRecords | Mean ER/case |
|---|---:|---:|---:|---:|
| CASE_ONLY | 50/55 | 0.9091 | -- | -- |
| LITERATURE_ONLY | 51/55 | 0.9273 | 239 | 4.345 |
| GUIDELINE_ONLY | 50/55 | 0.9091 | 70 | 1.273 |
| FULL_MAS | 51/55 | 0.9273 | 306 | 5.564 |

## Paired transitions

### CASE_ONLY -> LITERATURE_ONLY

- Both correct: 50
- Corrections: 1 — 159_111
- Regressions: 0 — (none)
- Both incorrect: 4
- Prediction changes: 1 — 159_111

### CASE_ONLY -> GUIDELINE_ONLY

- Both correct: 50
- Corrections: 0 — (none)
- Regressions: 0 — (none)
- Both incorrect: 5
- Prediction changes: 0 — (none)

### CASE_ONLY -> FULL_MAS

- Both correct: 50
- Corrections: 1 — 159_111
- Regressions: 0 — (none)
- Both incorrect: 4
- Prediction changes: 1 — 159_111

### LITERATURE_ONLY -> FULL_MAS

- Both correct: 51
- Corrections: 0 — (none)
- Regressions: 0 — (none)
- Both incorrect: 4
- Prediction changes: 0 — (none)

### GUIDELINE_ONLY -> FULL_MAS

- Both correct: 50
- Corrections: 1 — 159_111
- Regressions: 0 — (none)
- Both incorrect: 4
- Prediction changes: 1 — 159_111

## Complementarity

- Literature correct / Guideline incorrect: 159_111
- Guideline correct / Literature incorrect: (none)
- Both correct: 571_170, 121_114, 233_104, 354_166, 467_92, 617_119, 320_142, 241_229, 16_131, 91_35, 87_54, 299_104, 566_149, 460_174, 235_107, 615_118, 50_160, 555_51, 531_58, 171_226, 74_63, 493_107, 114_96, 449_151, 577_105, 297_50, 274_73, 52_144, 254_89, 76_87, 175_53, 504_87, 333_90, 13_150, 296_17, 266_138, 484_175, 185_66, 65_218, 466_91, 231_180, 576_103, 433_118, 512_153, 456_200, 390_188, 146_231, 367_119, 93_31, 107_206
- Both incorrect: 61_92, 597_180, 326_173, 337_31

## Validation

All four conditions contain exactly 55 unique cases. CASE_ONLY and FULL_MAS are byte-source-reused predictions from the final run. Retrieval and argument mining were not executed. The 110 new prompts were saved before evaluation and contain no gold fields or markers.
