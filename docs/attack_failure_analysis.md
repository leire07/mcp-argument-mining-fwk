# Attack relation failure analysis

## Scope

This analysis uses the same five validation cases and the same 12 gold relation
endpoints as the oracle candidate-pair diagnostic. It is not an end-to-end
evaluation. The RelationAgent received the full reconstructed case text in
`CLINICAL_CONTEXT`, the two endpoint components in `COMPONENTS`, and the directed
candidate pair in `CANDIDATE_PAIRS`. Gold Support/Attack labels were withheld.

The confidence values returned by the agent are reported in the raw artifacts but
are not interpreted as calibrated probabilities.

## The three gold Attack relations

| Case | Source | Target | Gold | Predicted | Attack mechanism | Context needed | Context supplied | Probable failure reason |
|---|---|---|---|---|---|---|---|---|
| `274_73` | `A 52-year-old man ... melena ... without hemodynamic repercussions.` | `Surgery is indicated in massive bleeding or bleeding refractory to medical treatment.` | Attack | None | Missing or incompatible clinical criterion; the source describes no hemodynamic repercussions, while the target requires massive or refractory bleeding. | The relation requires comparing the patient's described condition with the target's explicit applicability conditions. | Full case text, question, all five options, correct answer, and explanatory annotations were in `analysed_text`; only the source and target spans were listed as endpoint components. | The prompt's former contradiction-centered definition did not make weakening by an absent applicability criterion explicit. |
| `235_107` | `Severe aplastic anemia and not a candidate for allogeneic transplant because of his age.` | `Chemotherapy and if response autologous transplantation of hematopoietic progenitors.` | Attack | None | Incompatibility with the proposed treatment and a competing treatment conclusion; the annotation contrasts the case explanation with an incorrect option. | The relation requires reading the age constraint and treatment alternatives in the question context, not just detecting negation inside the target. | Full case text, question, five options, correct answer, explanation, and the two endpoint spans were supplied. | The model likely treated the source as background patient information rather than evidence against the proposed option. |
| `266_138` | `it could also be correct 2 (echocardiogram) ... suspicion of associated cardiopathy ...` | `The correct answer could be respiratory polygraphy ...` | Attack | None | Incompatible alternatives / weakening of a conclusion; the source introduces an alternative explanation and explicitly reduces certainty in the target. | The relation requires comparing two candidate answers and recognizing that support for a competing alternative attacks the target conclusion. | Full case text, question, five options, explanatory annotations, and both endpoint spans were supplied. | The model likely interpreted both components as independently plausible statements and missed the directed competition between conclusions. |

## Prompt change

The only intended experimental change was to `RELATION_PROMPT`. The original
definition said to use `attack` when the source contradicts the target. It was
expanded to state that Attack can also be evidence against a target, weakening or
undermining its conclusion, identifying an incompatible or missing criterion,
giving a contraindication, or supporting an incompatible alternative. It also said
that explicit negation is not required and that `none` is reserved for the absence
of a meaningful inferential relation.

No model, candidate generation, ComponentAgent, retrieval, MCP, or temperature was
changed. The missing `time` import restored the existing all-pairs pilot timing and
was not a behavioral experiment change.

## BEFORE versus AFTER

### Oracle pairs: 12 pairs

| Metric | Before | After |
|---|---:|---:|
| Support precision | 1.000 | 1.000 |
| Support recall | 1.000 | 1.000 |
| Support F1 | 1.000 | 1.000 |
| Attack precision | 0.000 | 0.000 |
| Attack recall | 0.000 | 0.000 |
| Attack F1 | 0.000 | 0.000 |
| Accuracy | 0.750 | 0.750 |
| Macro-F1 | 0.500 | 0.500 |
| Predicted Support | 9 | 9 |
| Predicted Attack | 0 | 0 |
| Predicted None | 3 | 3 |

The expanded definition did not recover any of the three Attack relations when
the endpoints were supplied directly.

### All directed pairs: 426 pairs

| Metric | Before | After |
|---|---:|---:|
| Support precision | 0.300 | 0.180 |
| Support recall | 1.000 | 1.000 |
| Support F1 | 0.462 | 0.305 |
| Attack precision | 0.000 | 0.011 |
| Attack recall | 0.000 | 0.333 |
| Attack F1 | 0.000 | 0.021 |
| Macro-F1 | 0.231 | 0.163 |
| Predicted Support | 30 | 50 |
| Predicted Attack | 55 | 91 |
| Predicted None | 341 | 285 |

The single recovered Attack was outweighed by a large increase in false-positive
Support and Attack predictions. The change did not improve the aggregate result.

## Conclusion

The oracle result rules out candidate generation as the primary explanation for
the missing Attack labels: the three gold endpoints were supplied and all were
still classified as None. However, the minimal general prompt expansion was not
sufficient. The RelationAgent is not yet usable for reliable relation
construction: it preserves Support recall but has poor precision, and its Attack
classification remains effectively unusable. Candidate generation should remain
unchanged for now. The next investigation should focus on relation semantics,
directional framing, and structured contextualization before evaluating predicted
components or connecting the agent to RAG EvidenceRecords.