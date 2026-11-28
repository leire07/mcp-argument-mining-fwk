# Proposition

**Purpose:** represent a canonical proposition independently of its generator. **Producer:** `PropositionConstructionPort`. **Consumers:** relation identification, graph construction, and provenance services.

Fields: `proposition_id`, `text`, `source_span`, optional L/I node identifiers, `generated_by`, `confidence`, and `quality_flags`. `source_span` records external or clinical origin, offsets, and the corresponding `evidence_id` or `clinical_case_id`.

Reduced real example:

```json
{"proposition_id":"cl_4daa60b92aa491204a0accb5","text":"Preimplantation genetic testing comprises a group of genetic assays used to evaluate embryos before transfer to the uterus.","source_span_id":"sp_ab31192727a63ff0cd5c5f4c","evidence_id":"ev_3051fc1824f709459acd49e0"}
```

It links to an EvidenceRecord or ClinicalCase, ArgumentRelation objects, and a graph node.

