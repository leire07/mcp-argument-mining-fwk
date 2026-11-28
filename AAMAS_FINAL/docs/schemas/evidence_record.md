# EvidenceRecord

**Purpose:** represent a canonical external evidence passage. **Producer:** `RetrievalPort`. **Consumers:** segmentation and provenance services.

Required fields: `evidence_id` and `passage_text`. Source fields include `document_id`, `title`, `source`, `url`, and `raw_file`. Provenance includes `retrieval_query`, `provenance[].retrieved_by`, tool, timestamp, and rank when available. Additional source metadata is preserved.

Reduced real example:

```json
{"evidence_id":"ev_3051fc1824f709459acd49e0","document_id":"PMID:32080053","source":"europe_pmc","url":"https://europepmc.org/article/MED/32080053","raw_file":"agents/guideline_agent/raw/6fc27a65cbf64f238b29800dcfbc6da6.json"}
```

It links to `SourceSpan.evidence_id` and `traceability.json`.

