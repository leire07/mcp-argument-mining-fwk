# Final validation results

Frozen evaluation on all 55 eligible rows of `HiTZ/casimedicos-arg`, configuration `en`, split `validation`. Eight of the 63 validation rows were excluded solely because `text` was null. The test split was not accessed.

| Condition | Correct | Total | Accuracy |
|---|---:|---:|---:|
| CASE_ONLY | 50 | 55 | 0.9091 |
| CASE_EVIDENCE | 51 | 55 | 0.9273 |
| CASE_PROPOSITIONS | 51 | 55 | 0.9273 |
| CASE_XAIF | 51 | 55 | 0.9273 |

Paired comparison: external evidence corrected case `159_111` and introduced no regression relative to `CASE_ONLY`. No prediction changed from `CASE_EVIDENCE` to `CASE_PROPOSITIONS`, or from `CASE_PROPOSITIONS` to `CASE_XAIF`.

- `config.json`: frozen protocol and inputs.
- `predictions.csv`: 220 post-evaluation records, one per case and condition.
- `summary.json`: aggregate metrics, paired transitions, per-case artifact counts and integrity checks.
- `errors.json`: empty because all 55 eligible cases completed.

Gold answers were loaded only after each prediction was produced. The final run reused frozen retrieval, external propositions and historical external relations; it did not call retrieval, SARIM or English Debate.

