# Provenance evaluation

Case: `107_206`  
Starting point: `08_graph.predicted.xaif.json:AIF.nodes[type=I]`  

C1 and C2 are operational provenance categories over the same final xAIF. No C1+C2 configuration or new relation is generated.

## Metrics

| Category | Metric | Numerator | Denominator | Rate |
|---|---|---:|---:|---:|
| C1 | completeness | 3 | 3 | 1.0000 |
| C1 | integrity | 3 | 3 | 1.0000 |
| C1 | textual_reconstruction | 3 | 3 | 1.0000 |
| C1 | complete_traceability | 3 | 3 | 1.0000 |
| C2 | completeness | 19 | 19 | 1.0000 |
| C2 | integrity | 19 | 19 | 1.0000 |
| C2 | textual_reconstruction | 19 | 19 | 1.0000 |
| C2 | complete_traceability | 19 | 19 | 1.0000 |

## Relation endpoints

72/72 relations have both endpoints structurally traceable. Semantic correctness assessed: `False`.

## Controlled fault injection

| Fault | Target | Detected |
|---|---|---|
| C1_missing_source_artifact | `cp_cf8991edfd459fc03df207e8` | PASS |
| C1_invalid_span_id | `cp_cf8991edfd459fc03df207e8` | PASS |
| C1_valid_wrong_span_id | `cp_cf8991edfd459fc03df207e8` | PASS |
| C1_shifted_offsets | `cp_cf8991edfd459fc03df207e8` | PASS |
| C1_missing_clinical_case_id | `cp_cf8991edfd459fc03df207e8` | PASS |
| C1_wrong_clinical_case_id | `cp_cf8991edfd459fc03df207e8` | PASS |
| C2_missing_evidence_id | `cl_4daa60b92aa491204a0accb5` | PASS |
| C2_invalid_evidence_id | `cl_4daa60b92aa491204a0accb5` | PASS |
| C2_valid_wrong_evidence_id | `cl_4daa60b92aa491204a0accb5` | PASS |
| C2_shifted_offsets | `cl_4daa60b92aa491204a0accb5` | PASS |
| C2_missing_document_metadata | `cl_4daa60b92aa491204a0accb5` | PASS |
| C2_missing_retrieval_metadata | `cl_4daa60b92aa491204a0accb5` | PASS |
| C2_mismatched_passage_text | `cl_4daa60b92aa491204a0accb5` | PASS |
| C2_mismatched_retrieval_query | `cl_4daa60b92aa491204a0accb5` | PASS |
| REL_invalid_target_endpoint | `relation:rel_fbd983679e39e8b195241e02` | PASS |

## Metric definitions

- **Completeness:** every required provenance object/reference for the category is present.
- **Integrity:** identifiers and category metadata agree across xAIF, mappings, propositions, spans, traceability, and retrieval artifacts.
- **Textual reconstruction:** stored offsets reproduce the exact source span from the clinical case or EvidenceRecord passage; this does not evaluate semantic truth.
- **Complete traceability:** all structural checks above pass for the unit. `UNVERIFIABLE` remains in the denominator.
- Proposition/span text equality is reported separately as `proposition_text_exact_when_extractive`; an unverified reformulation does not become a semantic correctness test or invalidate the structural route by itself.
