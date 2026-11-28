# RelationAgent + English Debate Attack fusion

## Protocol

This experiment combines two existing prediction files over the same 12 gold
relation endpoints. Neither model was rerun.

- Baseline: existing `RelationAgent` oracle predictions
- Attack detector: `raruidol/ArgumentMining-EN-ARI-Debate`
- Frozen revision: `56f9c3dd394fac5168f56ba21c531aa6f4011a06`
- Fusion rule: replace baseline `NONE` with `ATTACK` only when the detector
  predicts `ATTACK`
- A baseline `SUPPORT` can never be overridden
- Gold is used only after fusion for evaluation
- No TEST data and no modification to the main pipeline or `AAMAS_FINAL`

## Results

| Metric | RelationAgent | RelationAgent + Attack detector |
|---|---:|---:|
| Correct | 9/12 | 11/12 |
| Accuracy | 0.7500 | 0.9167 |
| Support F1 | 1.0000 | 1.0000 |
| Attack precision | 0.0000 | 1.0000 |
| Attack recall | 0.0000 | 0.6667 |
| Attack F1 | 0.0000 | 0.8000 |
| Macro-F1 Support/Attack | 0.5000 | 0.9000 |

The fusion corrects the Attack relations in cases `235_107` and `266_138`.
The Attack in `274_73` remains `NONE`. No baseline-correct prediction changes.

## Interpretation boundary

This is an oracle endpoint diagnostic with 9 Support and 3 Attack relations. It
contains no gold NONE pair, so the absence of regressions does not measure the
risk of converting unrelated candidates into Attack. The separate 742-pair
validation evaluation showed 10 NONE-to-ATTACK errors from English Debate.
Therefore, this result demonstrates potential benefit from conservative fusion,
but does not establish end-to-end improvement. A definitive comparison requires
baseline and fused predictions on the same full candidate set.

