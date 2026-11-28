# RunManifest

**Purpose:** support run reproducibility. **Producer:** pipeline. **Consumers:** auditing and evaluation.

Fields include `run_id`, `case_id`, timestamps, status, stages, artifacts, warnings, and errors. Each stage records its port, adapter, backend, version, model, configuration, experimental status, and artifacts. Every artifact includes a SHA-256 hash of the distributed file bytes.

Reduced example:

```json
{"relation_identification":{"port":"RelationIdentificationPort","adapter":"SARIMAdapter","backend":"oAMF SARIM","model":"app/svm_pipeline.joblib","experimental":true}}
```

It links all run outputs, including `traceability.json`.

