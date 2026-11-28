# TraceabilityIndex

**Purpose:** index links between graph elements and their sources without duplicating all artifact text. **Producer:** provenance service. **Consumers:** validator, auditing, and evaluation.

Fields: `schema_version`, `case_id`, `run_id`, `propositions`, `relations`, and `artifacts`. Each proposition entry records its node, span, origin type, and artifact references. Each relation entry records its endpoints, graph node, and generation metadata.

Reduced example:

```json
{"proposition_id":"cl_4daa60b92aa491204a0accb5","xaif_node_id":2,"span_id":"sp_ab31192727a63ff0cd5c5f4c","origin_type":"external","evidence_id":"ev_3051fc1824f709459acd49e0","source_artifact":{"path":"03_evidence_records.json","json_pointer":"/0"}}
```

It references EvidenceRecord or ClinicalCase, ArgumentGraph, and RunManifest artifacts.

