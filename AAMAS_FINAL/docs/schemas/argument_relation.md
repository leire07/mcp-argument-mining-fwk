# ArgumentRelation

**Purpose:** represent a directed relation between two propositions. **Producer:** `RelationIdentificationPort`. **Consumers:** graph construction and evaluation.

Required fields: `relation_id`, `source_proposition_id`, `target_proposition_id`, and `relation_type`. Metadata fields: `generated_by`, `run_id`, and `confidence`. Supported types: `support`, `attack`, `rephrase`, and `none`.

Reduced real example:

```json
{"relation_id":"rel_fbd983679e39e8b195241e02","source_proposition_id":"cl_4daa60b92aa491204a0accb5","target_proposition_id":"cl_e9265ed3ab2d3d25cbfa0d26","relation_type":"support","confidence":null}
```

Each endpoint links independently to its traceability entry. Provenance does not certify the semantic correctness of the relation.

