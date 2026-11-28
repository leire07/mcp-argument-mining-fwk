# Traceability

Traceability records where each proposition originated. It is preserved throughout the pipeline and published as a lightweight index in `traceability.json`.

For external evidence:

```text
graph node -> Proposition -> SourceSpan -> EvidenceRecord
-> passage_text -> document/source -> retrieval agent/tool/query
```

For case-derived content:

```text
graph node -> Proposition -> SourceSpan -> ClinicalCase.clinical_case
```

Offsets are checked against the original text. Relations retain their own IDs, endpoints, backend, run, and confidence metadata. Valid endpoint provenance does not establish that a Support or Attack prediction is semantically correct; semantic correctness requires a separate evaluation.

`TraceabilityValidator` measures coverage for external and case-derived propositions and verifies that both endpoints of each relation are traceable. Unknown fields remain `null`.

